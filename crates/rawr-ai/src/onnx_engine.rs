//! Hardware-accelerated local ONNX Runtime inference engine (`ort` 2.0).
//!
//! Provides a process-wide cached session pool with automatic execution provider
//! selection (`CUDA` -> `TensorRT-RTX` -> `DirectML` on Windows x64; `WebGPU` (Metal via Dawn)
//! on macOS arm64; `CoreML` on Intel macOS; `CUDA` -> `TensorRT-RTX` or `WebGPU` on Linux x64;
//! multi-threaded `CPU` fallback), dynamic `FP16`/`FP32` tensor dispatch, and full pre/post-processing pipelines for:
//! - Subject / Background segmentation (`BiRefNet Lite FP16` / `RMBG-1.4 INT8`)
//! - Sky segmentation (`SegFormer-B2` / `SegFormer-B0 ADE20K` or single-channel binary sky models)
//! - Monocular depth estimation (`Depth Anything V2 Base FP16` / `Small INT8`)
//! - Tiled neural photo denoising (`NAFNet-SIDD-width64` / `SCUNet-PSNR`)

use crate::culling::{DetectedFace, compute_face_embedding_16_from_rgb8, detect_faces_with_models};
use crate::denoise::{
    apply_wb_and_highlight_reconstruction, decoded_to_linear_rec2020, mirror_coord,
    pack_linear_rec2020_f16,
};
use crate::masks::{
    AiMaskTarget, GeneratedMask, compute_target_dims, extract_rgb_preview, guided_filter_rgb,
    quantize_u8,
};
use crate::models::{
    AiError, AiExecutionProvider, AiModelKind, DenoiseModelId, DenoiseModelSpec,
    DenoisePipelineKind, ModelManager, ModelSpec,
};
use crate::object_people::{PeopleMaskPart, people_part_class_indices};
use crate::upscale::build_sr_metadata;
use half::f16;
use ort::environment::Environment;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel, SessionBuilder};
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorElementType, TensorRef, Value, ValueType};
use rawr_color::{REC2020_TO_SRGB, SRGB_TO_REC2020, linear_to_srgb, srgb_to_linear};
use rawr_core::{CfaPattern, ObjectPromptPoint};
use rawr_decode::{DecodedImage, DecodedPixels};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};
use tracing::{debug, info, warn};

/// Maximum number of ONNX sessions kept resident in RAM/VRAM simultaneously.
pub(crate) const MAX_CACHED_SESSIONS: usize = 3;

/// Maximum combined `.onnx` weight file size across cached sessions (512 MB).
///
/// Always retains at least the newly loaded session, and keeps MobileSAM's paired
/// `mobile_sam_image_encoder.onnx` + `sam_mask_decoder_single.onnx` (~43 MB combined)
/// together whenever possible.
pub(crate) const MAX_CACHED_SESSION_BYTES: u64 = 512 * 1024 * 1024;

pub(crate) struct CachedSession {
    session: Session,
    provider: AiExecutionProvider,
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
    cached: Arc<Mutex<T>>,
    last_used_ns: Arc<AtomicU64>,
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

struct CachedSamEmbedding {
    model_path: PathBuf,
    src_width: u32,
    src_height: u32,
    content_fingerprint: u64,
    emb_shape: Vec<i64>,
    emb_data: Arc<Vec<f32>>,
    in_w: usize,
    in_h: usize,
    new_w: usize,
    new_h: usize,
    provider_label: String,
}

const SAM_EMBEDDING_CACHE_CAPACITY: usize = 2;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
static SESSION_EPOCH: OnceLock<Instant> = OnceLock::new();
static SESSION_CACHE: OnceLock<Mutex<HashMap<PathBuf, SessionCacheSlot>>> = OnceLock::new();
static SAM_EMBEDDING_CACHE: OnceLock<Mutex<Vec<CachedSamEmbedding>>> = OnceLock::new();

fn session_epoch() -> Instant {
    *SESSION_EPOCH.get_or_init(Instant::now)
}

fn session_now_ns() -> u64 {
    let epoch = session_epoch();
    Instant::now()
        .saturating_duration_since(epoch)
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

fn epoch_ns_to_instant(ns: u64) -> Instant {
    session_epoch() + Duration::from_nanos(ns)
}

fn sam_embedding_cache() -> &'static Mutex<Vec<CachedSamEmbedding>> {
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

    let evicted_count = evicted.len();
    if evicted_count == 0 {
        return 0;
    }

    let freed_bytes = evicted
        .iter()
        .map(|(_, _, bytes)| *bytes)
        .fold(0u64, u64::saturating_add);
    let evicted_paths: Vec<PathBuf> = evicted.iter().map(|(p, _, _)| p.clone()).collect();

    drop(evicted);
    prune_sam_embeddings(&evicted_paths, cache_now_empty);

    info!(
        "Evicted {} idle ONNX session(s) (~{:.1} MB weights freed)",
        evicted_count,
        freed_bytes as f64 / (1024.0 * 1024.0)
    );

    evicted_count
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

    evicted_count
}

/// Returns `(cached_session_count, total_weight_bytes)` for all currently cached ONNX sessions.
pub fn loaded_session_stats() -> (usize, u64) {
    let map = session_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let total_bytes = map
        .values()
        .map(|slot| slot.file_len)
        .fold(0u64, u64::saturating_add);
    (map.len(), total_bytes)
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

/// Returns the bounded multi-threaded CPU intra-op thread count used across sessions
/// so residual CPU nodes and CPU fallback never stall on a single core.
fn default_cpu_intra_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4)
}

#[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
fn coreml_cache_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("rawr_coreml_cache");
    let _ = fs::create_dir_all(&dir);
    dir
}

/// Returns `true` when `provider` supports 512px+ restoration tiles efficiently on GPU.
fn provider_supports_large_tiles(provider: AiExecutionProvider) -> bool {
    provider.is_nvidia_gpu()
        || (cfg!(target_os = "macos") && provider == AiExecutionProvider::WebGpu)
}

enum ModelSource<'a> {
    File(&'a Path),
    #[cfg(test)]
    Memory(&'a [u8]),
}

impl ModelSource<'_> {
    fn commit_default(&self, builder: &mut SessionBuilder) -> ort::Result<Session> {
        match self {
            Self::File(path) => builder.commit_from_file(path),
            #[cfg(test)]
            Self::Memory(bytes) => builder.commit_from_memory(bytes),
        }
    }

    #[cfg(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "linux", target_arch = "x86_64")
    ))]
    fn prepare_for_webgpu(&self) -> (Option<Vec<u8>>, Vec<String>) {
        // ONNX Runtime WebGPU (Dawn/Metal & Vulkan) exhibits three graph-level issues on
        // modern vision/restoration networks:
        // 1. FP16 spatial reductions (`ReduceMean`, `GlobalAveragePool`, etc.) accumulate in f16
        //    and overflow `65504.0` to `NaN` on >=256px tiles (which a trailing `Clip` clamps to 0).
        // 2. LayerNorm `Pow(x, 2.0)` nodes stall/break WebGPU fusion (~3-4x slowdown vs `Mul(x, x)`).
        // 3. Wide `Split` nodes (>7 outputs, e.g. BiRefNet's 16-way/32-way decoder patch splits)
        //    exceed WebGPU's `maxStorageBuffersPerShaderStage` limit (8-10) in ORT's unchunked
        //    WebGPU `Split` kernel, so we force only those wide `Split` nodes to CPU via
        //    `forceCpuNodeNames` while keeping all compute-heavy ops on GPU.
        let owned_bytes;
        let raw_opt: Option<&[u8]> = match self {
            Self::File(path) => {
                owned_bytes = fs::read(path).ok();
                owned_bytes.as_deref()
            }
            #[cfg(test)]
            Self::Memory(bytes) => Some(bytes),
        };
        let Some(raw) = raw_opt else {
            return (None, Vec::new());
        };
        let force_cpu = collect_webgpu_force_cpu_nodes(raw);
        let patched = sanitize_onnx_for_webgpu(raw);
        (patched, force_cpu)
    }
}

/// Builds a [`Session`] from an on-disk `.onnx` file, preferring GPU execution providers
/// (`CUDA` when enabled -> `DirectML` on Windows / `WebGPU` (Metal) on macOS arm64 / `CoreML`
/// on Intel macOS / `WebGPU` on Linux x86_64) with automatic graceful multi-threaded CPU fallback.
fn build_session_from_file(path: &Path) -> Result<(Session, AiExecutionProvider), AiError> {
    let label = path.display().to_string();
    build_session_with_gpu_fallback(&label, ModelSource::File(path))
}

/// Builds a [`Session`] from in-memory `.onnx` protobuf bytes using the same GPU-first
/// execution provider priority chain and automatic CPU fallback.
#[cfg(test)]
pub(crate) fn build_session_from_memory(
    model_bytes: &[u8],
) -> Result<(Session, AiExecutionProvider), AiError> {
    build_session_with_gpu_fallback("<in-memory>", ModelSource::Memory(model_bytes))
}

fn build_session_with_gpu_fallback(
    source_label: &str,
    source: ModelSource<'_>,
) -> Result<(Session, AiExecutionProvider), AiError> {
    let env = get_ort_env()?;
    let cpu_threads = default_cpu_intra_threads();

    // 1. NVIDIA CUDA GPU EP (default on Windows x86_64; opt-in `--features cuda` on Linux x86_64).
    #[cfg(any(feature = "cuda", all(target_os = "windows", target_arch = "x86_64")))]
    {
        use ort::ep;

        let cuda_attempt = (|| -> ort::Result<Session> {
            let cuda = ep::CUDA::default()
                .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
                .build()
                .error_on_failure();
            let mut builder = Session::builder(env)?
                .with_auto_device(AutoDevicePolicy::PreferCPU)?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_intra_threads(cpu_threads)?
                .with_execution_providers([cuda])?;
            source.commit_default(&mut builder)
        })();

        match cuda_attempt {
            Ok(session) => return Ok((session, AiExecutionProvider::Cuda)),
            Err(err) => {
                warn!(
                    "CUDA GPU execution provider unavailable for {source_label} ({err}); trying next provider"
                );
            }
        }
    }

    // 2. NVIDIA TensorRT-RTX GPU EP (zero-toolkit RTX acceleration when CUDA EP is unavailable).
    #[cfg(any(feature = "cuda", all(target_os = "windows", target_arch = "x86_64")))]
    {
        use ort::ep;

        let nvrtx_attempt = (|| -> ort::Result<Session> {
            let nvrtx = ep::NVRTX::default().build().error_on_failure();
            let mut builder = Session::builder(env)?
                .with_auto_device(AutoDevicePolicy::PreferCPU)?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_intra_threads(cpu_threads)?
                .with_execution_providers([nvrtx])?;
            source.commit_default(&mut builder)
        })();

        match nvrtx_attempt {
            Ok(session) => return Ok((session, AiExecutionProvider::TensorRtRtx)),
            Err(err) => {
                warn!(
                    "TensorRT-RTX GPU execution provider unavailable for {source_label} ({err}); trying next provider"
                );
            }
        }
    }

    // 3. Windows: DirectML (DirectX 12 GPU across NVIDIA, AMD, and Intel).
    #[cfg(target_os = "windows")]
    {
        use ort::ep;

        let dml_attempt = (|| -> ort::Result<Session> {
            let dml = ep::DirectML::default()
                .with_device_filter(ep::directml::DeviceFilter::Gpu)
                .with_performance_preference(ep::directml::PerformancePreference::HighPerformance)
                .build()
                .error_on_failure();
            // DirectML requires disabling memory pattern optimization and parallel execution.
            let mut builder = Session::builder(env)?
                .with_auto_device(AutoDevicePolicy::PreferCPU)?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_intra_threads(cpu_threads)?
                .with_memory_pattern(false)?
                .with_parallel_execution(false)?
                .with_execution_providers([dml])?;
            source.commit_default(&mut builder)
        })();

        match dml_attempt {
            Ok(session) => return Ok((session, AiExecutionProvider::DirectML)),
            Err(err) => {
                warn!(
                    "DirectML GPU execution provider unavailable for {source_label} ({err}); falling back to CPU"
                );
            }
        }
    }

    // 4. WebGPU GPU EP (macOS aarch64 primary GPU via Dawn/Metal; Linux x86_64 primary GPU via Dawn/Vulkan).
    //
    // On Apple Silicon, WebGPU executes dynamic-shape restoration graphs (TreeNet, RawNIND,
    // NAFNet, SCUNet, etc.) directly on Metal GPU without CoreML's 79–368 subgraph fragmentation
    // or MPSGraph aborts, achieving 10x–400x speedup over CoreML with bit-accurate FP32 parity.
    #[cfg(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "linux", target_arch = "x86_64")
    ))]
    {
        use ort::ep;

        let webgpu_attempt = (|| -> ort::Result<Session> {
            let (patched_bytes, force_cpu_nodes) = source.prepare_for_webgpu();
            let mut wgpu_ep = ep::WebGPU::default()
                .with_preferred_layout(ep::webgpu::PreferredLayout::NHWC)
                .with_storage_buffer_cache_mode(ep::webgpu::BufferCacheMode::Bucket);
            if !force_cpu_nodes.is_empty() {
                info!(
                    "Routing {} wide Split node(s) to CPU for WebGPU session {} (exceeds maxStorageBuffersPerShaderStage)",
                    force_cpu_nodes.len(),
                    source_label
                );
                wgpu_ep = wgpu_ep.with_force_cpu_node_names(force_cpu_nodes.join("\n"));
            }
            let wgpu = wgpu_ep.build().error_on_failure();
            let mut builder = Session::builder(env)?
                .with_auto_device(AutoDevicePolicy::PreferCPU)?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_intra_threads(cpu_threads)?
                .with_execution_providers([wgpu])?;
            if let Some(bytes) = patched_bytes {
                builder.commit_from_memory(&bytes)
            } else {
                source.commit_default(&mut builder)
            }
        })();

        match webgpu_attempt {
            Ok(session) => return Ok((session, AiExecutionProvider::WebGpu)),
            Err(err) => {
                warn!(
                    "WebGPU GPU execution provider unavailable for {source_label} ({err}); falling back to CPU"
                );
            }
        }
    }

    // 5. Intel macOS: CoreML (WebGPU Dawn binary is only bundled on Apple Silicon).
    #[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
    {
        use ort::ep;

        let coreml_attempt = (|| -> ort::Result<Session> {
            let cache_dir = coreml_cache_dir();
            let coreml = ep::CoreML::default()
                .with_model_cache_dir(cache_dir.to_string_lossy())
                .build()
                .error_on_failure();
            let mut builder = Session::builder(env)?
                .with_auto_device(AutoDevicePolicy::PreferCPU)?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_intra_threads(cpu_threads)?
                .with_execution_providers([coreml])?;
            source.commit_default(&mut builder)
        })();

        match coreml_attempt {
            Ok(session) => return Ok((session, AiExecutionProvider::CoreML)),
            Err(err) => {
                warn!(
                    "CoreML GPU execution provider unavailable for {source_label} ({err}); falling back to CPU"
                );
            }
        }
    }

    // 6. Multi-threaded CPU fallback (always available).
    // `AutoDevicePolicy::PreferCPU` is essential on macOS so `ort` 2.0 does not silently
    // auto-attach the CoreML EP when we explicitly requested multi-threaded CPU execution.
    let mut builder = (|| -> ort::Result<SessionBuilder> {
        let b = Session::builder(env)?
            .with_auto_device(AutoDevicePolicy::PreferCPU)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(cpu_threads)?;
        Ok(b)
    })()
    .map_err(|e| {
        AiError::Inference(format!(
            "Failed to configure CPU ONNX session for {source_label}: {e}"
        ))
    })?;

    let session = source.commit_default(&mut builder).map_err(|e| {
        AiError::Inference(format!(
            "Failed to load ONNX session from {source_label}: {e}"
        ))
    })?;

    Ok((session, AiExecutionProvider::Cpu))
}

// ---------------------------------------------------------------------------
// Zero-dependency ONNX protobuf sanitizer for WebGPU (FP16 overflow + Pow(x,2))
// ---------------------------------------------------------------------------

#[cfg(any(
    test,
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
))]
mod webgpu_sanitize {
    use half::f16;
    use std::collections::HashMap;
    use tracing::info;

    #[derive(Clone, Copy)]
    enum PbVal<'a> {
        Varint(u64),
        Fixed64(&'a [u8]),
        Bytes(&'a [u8]),
        Fixed32(&'a [u8]),
    }

    fn pb_read_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
        let mut val = 0u64;
        let mut shift = 0u32;
        while *pos < buf.len() && shift < 64 {
            let b = buf[*pos];
            *pos += 1;
            val |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Some(val);
            }
            shift += 7;
        }
        None
    }

    fn pb_write_varint(out: &mut Vec<u8>, mut val: u64) {
        loop {
            let mut b = (val & 0x7f) as u8;
            val >>= 7;
            if val != 0 {
                b |= 0x80;
            }
            out.push(b);
            if val == 0 {
                break;
            }
        }
    }

    fn pb_parse_fields(buf: &[u8]) -> Option<Vec<(u32, PbVal<'_>)>> {
        let mut pos = 0usize;
        let mut fields = Vec::new();
        while pos < buf.len() {
            let tag = pb_read_varint(buf, &mut pos)?;
            let field_num = (tag >> 3) as u32;
            let wire_type = tag & 7;
            let val = match wire_type {
                0 => PbVal::Varint(pb_read_varint(buf, &mut pos)?),
                1 => {
                    if pos + 8 > buf.len() {
                        return None;
                    }
                    let slice = &buf[pos..pos + 8];
                    pos += 8;
                    PbVal::Fixed64(slice)
                }
                2 => {
                    let len = pb_read_varint(buf, &mut pos)? as usize;
                    if pos.checked_add(len)? > buf.len() {
                        return None;
                    }
                    let slice = &buf[pos..pos + len];
                    pos += len;
                    PbVal::Bytes(slice)
                }
                5 => {
                    if pos + 4 > buf.len() {
                        return None;
                    }
                    let slice = &buf[pos..pos + 4];
                    pos += 4;
                    PbVal::Fixed32(slice)
                }
                _ => return None,
            };
            fields.push((field_num, val));
        }
        Some(fields)
    }

    fn pb_write_field(out: &mut Vec<u8>, field_num: u32, val: PbVal<'_>) {
        let wt = match val {
            PbVal::Varint(_) => 0u64,
            PbVal::Fixed64(_) => 1u64,
            PbVal::Bytes(_) => 2u64,
            PbVal::Fixed32(_) => 5u64,
        };
        pb_write_varint(out, ((field_num as u64) << 3) | wt);
        match val {
            PbVal::Varint(v) => pb_write_varint(out, v),
            PbVal::Fixed64(b) | PbVal::Fixed32(b) => out.extend_from_slice(b),
            PbVal::Bytes(b) => {
                pb_write_varint(out, b.len() as u64);
                out.extend_from_slice(b);
            }
        }
    }

    /// Extracts a scalar numeric value from an ONNX `TensorProto` if it holds exactly 1 scalar element.
    fn pb_tensor_scalar_f64(tensor_bytes: &[u8]) -> Option<f64> {
        const ONNX_FLOAT: u64 = 1;
        const ONNX_INT64: u64 = 7;
        const ONNX_FLOAT16: u64 = 10;
        const ONNX_DOUBLE: u64 = 11;

        let fields = pb_parse_fields(tensor_bytes)?;
        let mut data_type = 0u64;
        let mut dims_product = 1u64;
        let mut raw_data: Option<&[u8]> = None;
        let mut float_val: Option<f32> = None;
        let mut double_val: Option<f64> = None;
        let mut int32_val: Option<u64> = None;
        let mut int64_val: Option<u64> = None;

        for (fn_num, val) in fields {
            match (fn_num, val) {
                (1, PbVal::Varint(d)) => dims_product = dims_product.saturating_mul(d),
                (1, PbVal::Bytes(packed)) => {
                    let mut p = 0;
                    while p < packed.len() {
                        let d = pb_read_varint(packed, &mut p)?;
                        dims_product = dims_product.saturating_mul(d);
                    }
                }
                (2, PbVal::Varint(dt)) => data_type = dt,
                (4, PbVal::Fixed32(b)) => {
                    float_val = Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                }
                (4, PbVal::Bytes(b)) if b.len() == 4 => {
                    float_val = Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                }
                (5, PbVal::Varint(v)) => int32_val = Some(v),
                (5, PbVal::Bytes(packed)) => {
                    let mut p = 0;
                    if let Some(v) = pb_read_varint(packed, &mut p)
                        && p == packed.len()
                    {
                        int32_val = Some(v);
                    }
                }
                (7, PbVal::Varint(v)) => int64_val = Some(v),
                (7, PbVal::Bytes(packed)) => {
                    let mut p = 0;
                    if let Some(v) = pb_read_varint(packed, &mut p)
                        && p == packed.len()
                    {
                        int64_val = Some(v);
                    }
                }
                (9, PbVal::Bytes(b)) => raw_data = Some(b),
                (10, PbVal::Fixed64(b)) => {
                    double_val = Some(f64::from_le_bytes([
                        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                    ]));
                }
                (10, PbVal::Bytes(b)) if b.len() == 8 => {
                    double_val = Some(f64::from_le_bytes([
                        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                    ]));
                }
                _ => {}
            }
        }

        if dims_product != 1 {
            return None;
        }

        match data_type {
            ONNX_FLOAT => {
                if let Some(b) = raw_data
                    && b.len() == 4
                {
                    return Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64);
                }
                float_val.map(|v| v as f64)
            }
            ONNX_FLOAT16 => {
                if let Some(b) = raw_data
                    && b.len() == 2
                {
                    return Some(f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32() as f64);
                }
                int32_val.map(|v| f16::from_bits((v & 0xffff) as u16).to_f32() as f64)
            }
            ONNX_DOUBLE => {
                if let Some(b) = raw_data
                    && b.len() == 8
                {
                    return Some(f64::from_le_bytes([
                        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                    ]));
                }
                double_val
            }
            ONNX_INT64 => {
                if let Some(b) = raw_data
                    && b.len() == 8
                {
                    return Some(
                        i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64,
                    );
                }
                int64_val.map(|v| (v as i64) as f64)
            }
            _ => None,
        }
    }

    /// Promotes an ONNX `TensorProto` from `FLOAT16` (10) to `FLOAT` (1) if needed.
    fn pb_promote_tensor_f16_to_f32(tensor_bytes: &[u8]) -> Option<Vec<u8>> {
        const ONNX_FLOAT: u64 = 1;
        const ONNX_FLOAT16: u64 = 10;

        let fields = pb_parse_fields(tensor_bytes)?;
        let is_f16 = fields
            .iter()
            .any(|(fn_num, val)| *fn_num == 2 && matches!(val, PbVal::Varint(ONNX_FLOAT16)));
        if !is_f16 {
            return None;
        }

        let mut out = Vec::with_capacity(tensor_bytes.len() * 2);
        for (fn_num, val) in fields {
            match (fn_num, val) {
                (2, PbVal::Varint(ONNX_FLOAT16)) => {
                    pb_write_field(&mut out, 2, PbVal::Varint(ONNX_FLOAT));
                }
                (9, PbVal::Bytes(raw)) => {
                    // Convert packed little-endian f16 raw_data -> packed little-endian f32 raw_data.
                    let mut f32_buf = Vec::with_capacity(raw.len() * 2);
                    for &chunk in raw.as_chunks::<2>().0 {
                        let v = f16::from_bits(u16::from_le_bytes(chunk)).to_f32();
                        f32_buf.extend_from_slice(&v.to_le_bytes());
                    }
                    pb_write_field(&mut out, 9, PbVal::Bytes(&f32_buf));
                }
                (5, PbVal::Varint(v)) => {
                    // ONNX stores FLOAT16 elements in `int32_data` (field 5); emit `float_data` (field 4).
                    let f = f16::from_bits((v & 0xffff) as u16).to_f32();
                    pb_write_field(&mut out, 4, PbVal::Fixed32(&f.to_le_bytes()));
                }
                (5, PbVal::Bytes(packed)) => {
                    let mut pos = 0;
                    let mut f32_buf = Vec::new();
                    while pos < packed.len() {
                        let v = pb_read_varint(packed, &mut pos)?;
                        let f = f16::from_bits((v & 0xffff) as u16).to_f32();
                        f32_buf.extend_from_slice(&f.to_le_bytes());
                    }
                    pb_write_field(&mut out, 4, PbVal::Bytes(&f32_buf));
                }
                _ => pb_write_field(&mut out, fn_num, val),
            }
        }
        Some(out)
    }

    /// Promotes `TypeProto.Tensor.elem_type` from `FLOAT16` (10) to `FLOAT` (1) inside a `ValueInfoProto`.
    fn pb_promote_value_info_f16_to_f32(vi_bytes: &[u8]) -> Option<Vec<u8>> {
        const ONNX_FLOAT: u64 = 1;
        const ONNX_FLOAT16: u64 = 10;

        let fields = pb_parse_fields(vi_bytes)?;
        let mut changed = false;
        let mut out = Vec::with_capacity(vi_bytes.len());
        for (fn_num, val) in fields {
            if fn_num == 2
                && let PbVal::Bytes(tp_bytes) = val
                && let Some(tp_fields) = pb_parse_fields(tp_bytes)
            {
                let mut tp_out = Vec::with_capacity(tp_bytes.len());
                for (tfn, tval) in tp_fields {
                    if tfn == 1
                        && let PbVal::Bytes(tt_bytes) = tval
                        && let Some(tt_fields) = pb_parse_fields(tt_bytes)
                    {
                        let mut tt_out = Vec::with_capacity(tt_bytes.len());
                        for (fn_tt, val_tt) in tt_fields {
                            if fn_tt == 1 && matches!(val_tt, PbVal::Varint(ONNX_FLOAT16)) {
                                changed = true;
                                pb_write_field(&mut tt_out, 1, PbVal::Varint(ONNX_FLOAT));
                            } else {
                                pb_write_field(&mut tt_out, fn_tt, val_tt);
                            }
                        }
                        pb_write_field(&mut tp_out, 1, PbVal::Bytes(&tt_out));
                    } else {
                        pb_write_field(&mut tp_out, tfn, tval);
                    }
                }
                pb_write_field(&mut out, 2, PbVal::Bytes(&tp_out));
            } else {
                pb_write_field(&mut out, fn_num, val);
            }
        }
        changed.then_some(out)
    }

    /// Sanitizes an ONNX model protobuf in memory for ONNX Runtime WebGPU (Dawn/Metal & Vulkan):
    /// - Replaces `Pow(x, 2.0)` nodes with `Mul(x, x)` to eliminate WebGPU `Pow` fusion breaks (3-4x speedup).
    /// - Promotes `FLOAT16` graphs containing spatial reduction/normalization ops (`ReduceMean`,
    ///   `GlobalAveragePool`, `LayerNormalization`, `InstanceNormalization`, `GroupNormalization`)
    ///   to `FLOAT32` to prevent WebGPU f16 accumulator overflow (`> 65504.0 -> NaN -> 0.0`).
    ///
    /// Returns `None` if no transformation is needed.
    pub(crate) fn sanitize_onnx_for_webgpu(model_bytes: &[u8]) -> Option<Vec<u8>> {
        const ONNX_FLOAT: u64 = 1;
        const ONNX_FLOAT16: u64 = 10;

        let model_fields = pb_parse_fields(model_bytes)?;
        let graph_bytes = model_fields.iter().find_map(|(fn_num, val)| {
            if *fn_num == 7
                && let PbVal::Bytes(b) = val
            {
                Some(*b)
            } else {
                None
            }
        })?;

        let graph_fields = pb_parse_fields(graph_bytes)?;

        // Pass 1: collect scalar constants == 2.0, check for FP16 tensors, reduction ops, and Pow(x, 2).
        let mut const_two_names: HashMap<&[u8], ()> = HashMap::new();
        let mut has_f16 = false;
        let mut has_reduction_op = false;
        let mut has_pow_node = false;

        for &(gfn, gval) in &graph_fields {
            match (gfn, gval) {
                (5, PbVal::Bytes(t_bytes)) => {
                    // GraphProto.initializer (TensorProto)
                    if let Some(tf) = pb_parse_fields(t_bytes) {
                        let mut name: Option<&[u8]> = None;
                        for (fn_t, vt) in tf {
                            if fn_t == 2 && matches!(vt, PbVal::Varint(ONNX_FLOAT16)) {
                                has_f16 = true;
                            } else if fn_t == 8
                                && let PbVal::Bytes(nm) = vt
                            {
                                name = Some(nm);
                            }
                        }
                        if let Some(nm) = name
                            && let Some(s) = pb_tensor_scalar_f64(t_bytes)
                            && (s - 2.0).abs() < 1e-6
                        {
                            const_two_names.insert(nm, ());
                        }
                    }
                }
                (1, PbVal::Bytes(n_bytes)) => {
                    // GraphProto.node (NodeProto)
                    if let Some(nf) = pb_parse_fields(n_bytes) {
                        let mut op_type: &[u8] = b"";
                        let mut first_out: Option<&[u8]> = None;
                        for &(fn_n, vn) in &nf {
                            if fn_n == 4
                                && let PbVal::Bytes(op) = vn
                            {
                                op_type = op;
                            } else if fn_n == 2
                                && first_out.is_none()
                                && let PbVal::Bytes(o) = vn
                            {
                                first_out = Some(o);
                            }
                        }
                        if matches!(
                            op_type,
                            b"ReduceMean"
                                | b"GlobalAveragePool"
                                | b"LayerNormalization"
                                | b"InstanceNormalization"
                                | b"GroupNormalization"
                        ) {
                            has_reduction_op = true;
                        } else if op_type == b"Pow" {
                            has_pow_node = true;
                        } else if op_type == b"Constant"
                            && let Some(out_name) = first_out
                        {
                            for &(fn_n, vn) in &nf {
                                if fn_n == 5
                                    && let PbVal::Bytes(a_bytes) = vn
                                    && let Some(af) = pb_parse_fields(a_bytes)
                                {
                                    for (fn_a, va) in af {
                                        if fn_a == 5
                                            && let PbVal::Bytes(t_bytes) = va
                                            && let Some(s) = pb_tensor_scalar_f64(t_bytes)
                                            && (s - 2.0).abs() < 1e-6
                                        {
                                            const_two_names.insert(out_name, ());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (11 | 12, PbVal::Bytes(vi_bytes))
                    if !has_f16 && pb_promote_value_info_f16_to_f32(vi_bytes).is_some() =>
                {
                    has_f16 = true;
                }
                _ => {}
            }
        }

        let promote_fp16 = has_f16 && has_reduction_op;
        let check_pow2 = has_pow_node && !const_two_names.is_empty();
        if !promote_fp16 && !check_pow2 {
            return None;
        }

        // Pass 2: rebuild GraphProto with requested rewrites.
        let mut pow_rewritten = 0usize;
        let mut new_graph = Vec::with_capacity(if promote_fp16 {
            graph_bytes.len() * 2
        } else {
            graph_bytes.len()
        });

        for &(gfn, gval) in &graph_fields {
            match (gfn, gval) {
                (1, PbVal::Bytes(n_bytes)) => {
                    let nf = pb_parse_fields(n_bytes)?;
                    let mut op_type: &[u8] = b"";
                    let mut inputs: Vec<&[u8]> = Vec::new();
                    for &(fn_n, vn) in &nf {
                        if fn_n == 4
                            && let PbVal::Bytes(op) = vn
                        {
                            op_type = op;
                        } else if fn_n == 1
                            && let PbVal::Bytes(inp) = vn
                        {
                            inputs.push(inp);
                        }
                    }

                    let rewrite_this_pow = check_pow2
                        && op_type == b"Pow"
                        && inputs.len() == 2
                        && const_two_names.contains_key(inputs[1]);

                    if !rewrite_this_pow && !promote_fp16 {
                        pb_write_field(&mut new_graph, 1, PbVal::Bytes(n_bytes));
                        continue;
                    }

                    let mut node_out = Vec::with_capacity(n_bytes.len());
                    if rewrite_this_pow {
                        pow_rewritten += 1;
                    }
                    for (fn_n, vn) in nf {
                        if rewrite_this_pow && fn_n == 4 {
                            pb_write_field(&mut node_out, 4, PbVal::Bytes(b"Mul"));
                        } else if rewrite_this_pow && fn_n == 1 {
                            // Emit both inputs as `inputs[0]` so `Pow(x, 2)` becomes `Mul(x, x)`.
                            pb_write_field(&mut node_out, 1, PbVal::Bytes(inputs[0]));
                        } else if promote_fp16
                            && fn_n == 5
                            && let PbVal::Bytes(a_bytes) = vn
                            && let Some(af) = pb_parse_fields(a_bytes)
                        {
                            let attr_name = af.iter().find_map(|(fa, va)| {
                                if *fa == 1
                                    && let PbVal::Bytes(nm) = va
                                {
                                    Some(*nm)
                                } else {
                                    None
                                }
                            });
                            let mut attr_out = Vec::with_capacity(a_bytes.len());
                            for (fa, va) in af {
                                if (fa == 5 || fa == 10)
                                    && let PbVal::Bytes(t_bytes) = va
                                {
                                    if let Some(promoted) = pb_promote_tensor_f16_to_f32(t_bytes) {
                                        pb_write_field(&mut attr_out, fa, PbVal::Bytes(&promoted));
                                    } else {
                                        pb_write_field(&mut attr_out, fa, PbVal::Bytes(t_bytes));
                                    }
                                } else if op_type == b"Cast"
                                    && attr_name == Some(b"to".as_slice())
                                    && fa == 3
                                    && matches!(va, PbVal::Varint(ONNX_FLOAT16))
                                {
                                    pb_write_field(&mut attr_out, 3, PbVal::Varint(ONNX_FLOAT));
                                } else {
                                    pb_write_field(&mut attr_out, fa, va);
                                }
                            }
                            pb_write_field(&mut node_out, 5, PbVal::Bytes(&attr_out));
                        } else {
                            pb_write_field(&mut node_out, fn_n, vn);
                        }
                    }
                    pb_write_field(&mut new_graph, 1, PbVal::Bytes(&node_out));
                }
                (5, PbVal::Bytes(t_bytes)) if promote_fp16 => {
                    if let Some(promoted) = pb_promote_tensor_f16_to_f32(t_bytes) {
                        pb_write_field(&mut new_graph, 5, PbVal::Bytes(&promoted));
                    } else {
                        pb_write_field(&mut new_graph, 5, PbVal::Bytes(t_bytes));
                    }
                }
                (11..=13, PbVal::Bytes(vi_bytes)) if promote_fp16 => {
                    if let Some(promoted) = pb_promote_value_info_f16_to_f32(vi_bytes) {
                        pb_write_field(&mut new_graph, gfn, PbVal::Bytes(&promoted));
                    } else {
                        pb_write_field(&mut new_graph, gfn, PbVal::Bytes(vi_bytes));
                    }
                }
                _ => pb_write_field(&mut new_graph, gfn, gval),
            }
        }

        if !promote_fp16 && pow_rewritten == 0 {
            return None;
        }

        info!(
            "Sanitized ONNX graph for WebGPU (promote_fp16_to_fp32={promote_fp16}, pow2_to_mul={pow_rewritten})"
        );

        let mut new_model = Vec::with_capacity(new_graph.len() + 256);
        for (fn_m, vm) in model_fields {
            if fn_m == 7 {
                pb_write_field(&mut new_model, 7, PbVal::Bytes(&new_graph));
            } else {
                pb_write_field(&mut new_model, fn_m, vm);
            }
        }
        Some(new_model)
    }

    /// Collects node names in an ONNX graph whose WebGPU shader would exceed WebGPU's
    /// `maxStorageBuffersPerShaderStage` limit (guaranteed minimum 8, Dawn Metal default 10).
    ///
    /// Specifically, ONNX Runtime's WebGPU `Split` kernel binds `1 input + N outputs` storage
    /// buffers in a single dispatch without chunking (unlike `Concat`, which chunks internally),
    /// causing models like BiRefNet-Lite (16-way and 32-way decoder `Split` ops) to fail at
    /// runtime unless those nodes are routed to CPU via `forceCpuNodeNames`.
    pub(crate) fn collect_webgpu_force_cpu_nodes(model_bytes: &[u8]) -> Vec<String> {
        let mut names = Vec::new();
        let Some(model_fields) = pb_parse_fields(model_bytes) else {
            return names;
        };
        let Some(graph_bytes) = model_fields.iter().find_map(|(fn_num, val)| {
            if *fn_num == 7
                && let PbVal::Bytes(b) = val
            {
                Some(*b)
            } else {
                None
            }
        }) else {
            return names;
        };
        let Some(graph_fields) = pb_parse_fields(graph_bytes) else {
            return names;
        };

        for &(gfn, gval) in &graph_fields {
            if gfn != 1 {
                continue;
            }
            let PbVal::Bytes(n_bytes) = gval else {
                continue;
            };
            let Some(nf) = pb_parse_fields(n_bytes) else {
                continue;
            };
            let mut op_type: &[u8] = b"";
            let mut node_name: &[u8] = b"";
            let mut num_outputs = 0usize;
            for (fn_n, vn) in nf {
                match (fn_n, vn) {
                    (4, PbVal::Bytes(op)) => op_type = op,
                    (3, PbVal::Bytes(nm)) => node_name = nm,
                    (2, PbVal::Bytes(_)) => num_outputs += 1,
                    _ => {}
                }
            }
            // 1 data input + num_outputs > 8 storage buffers (WebGPU spec minimum).
            if op_type == b"Split" && num_outputs > 7 && !node_name.is_empty() {
                names.push(String::from_utf8_lossy(node_name).into_owned());
            }
        }
        names
    }
}

#[cfg(any(
    test,
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
))]
pub(crate) use webgpu_sanitize::{collect_webgpu_force_cpu_nodes, sanitize_onnx_for_webgpu};

/// Returns `true` if `session`'s `input_idx`-th input tensor expects IEEE-754 `float16`.
fn session_input_expects_fp16(session: &Session, input_idx: usize) -> bool {
    matches!(
        session.inputs().get(input_idx).map(|o| o.dtype()),
        Some(ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        })
    )
}

/// Returns `true` if `session`'s first input tensor expects IEEE-754 `float16`.
#[cfg(test)]
pub(crate) fn session_expects_fp16_input(session: &Session) -> bool {
    session_input_expects_fp16(session, 0)
}

/// Constructs an ONNX Runtime input [`DynValue`] matching `session`'s `input_idx`-th input dtype
/// (`Float16` via `half::f16` or `Float32`).
fn create_input_tensor_at_index(
    session: &Session,
    input_idx: usize,
    shape: [usize; 4],
    data_f32: Vec<f32>,
) -> Result<DynValue, AiError> {
    if session_input_expects_fp16(session, input_idx) {
        let data_f16: Vec<f16> = data_f32.into_par_iter().map(f16::from_f32).collect();
        Tensor::from_array((shape, data_f16))
            .map(Value::into_dyn)
            .map_err(|e| AiError::Inference(format!("FP16 input tensor creation failed: {e}")))
    } else {
        Tensor::from_array((shape, data_f32))
            .map(Value::into_dyn)
            .map_err(|e| AiError::Inference(format!("FP32 input tensor creation failed: {e}")))
    }
}

/// Constructs a 2D `[1, 1]` conditioning tensor matching `session`'s `input_idx`-th input dtype
/// (`Float16` or `Float32`) for ISO-conditioned RAW models such as RawForge TreeNet.
fn create_cond_tensor_at_index(
    session: &Session,
    input_idx: usize,
    value: f32,
) -> Result<DynValue, AiError> {
    if session_input_expects_fp16(session, input_idx) {
        Tensor::from_array(([1usize, 1usize], vec![f16::from_f32(value)]))
            .map(Value::into_dyn)
            .map_err(|e| AiError::Inference(format!("FP16 cond tensor creation failed: {e}")))
    } else {
        Tensor::from_array(([1usize, 1usize], vec![value]))
            .map(Value::into_dyn)
            .map_err(|e| AiError::Inference(format!("FP32 cond tensor creation failed: {e}")))
    }
}

/// Constructs an ONNX Runtime input [`DynValue`] matching `session`'s first input dtype
/// (`Float16` via `half::f16` or `Float32`).
pub(crate) fn create_input_tensor_for_session(
    session: &Session,
    shape: [usize; 4],
    data_f32: Vec<f32>,
) -> Result<DynValue, AiError> {
    create_input_tensor_at_index(session, 0, shape, data_f32)
}

/// Extracts an ONNX Runtime output tensor (`Float16` or `Float32`) uniformly into `(shape, Vec<f32>)`.
pub(crate) fn extract_tensor_as_f32(value: &DynValue) -> Result<(Vec<i64>, Vec<f32>), AiError> {
    match value.dtype() {
        ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        } => {
            let (shape, data) = value.try_extract_tensor::<f16>().map_err(|e| {
                AiError::Inference(format!("Failed to extract FP16 output tensor: {e}"))
            })?;
            let f32_data: Vec<f32> = data.par_iter().map(|v| v.to_f32()).collect();
            Ok((shape.iter().copied().collect(), f32_data))
        }
        _ => {
            let (shape, data) = value.try_extract_tensor::<f32>().map_err(|e| {
                AiError::Inference(format!("Failed to extract FP32 output tensor: {e}"))
            })?;
            Ok((shape.iter().copied().collect(), data.to_vec()))
        }
    }
}

/// Resolves `(width, height)` from the session's first input tensor if static `[N, C, H, W]`,
/// falling back to `(default_w, default_h)` for dynamic dimensions.
fn resolve_input_hw(session: &Session, default_w: usize, default_h: usize) -> (usize, usize) {
    if let Some(outlet) = session.inputs().first()
        && let ValueType::Tensor { shape, .. } = outlet.dtype()
        && shape.len() == 4
    {
        let h = if shape[2] > 0 {
            shape[2] as usize
        } else {
            default_h
        };
        let w = if shape[3] > 0 {
            shape[3] as usize
        } else {
            default_w
        };
        return (w.max(1), h.max(1));
    }
    (default_w.max(1), default_h.max(1))
}

/// Runs real ONNX semantic mask inference (`Subject`, `Background`, `Sky`, or `Depth`)
/// using the resolved [`ModelSpec`] and weight file at `model_path`.
pub fn infer_semantic_mask(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    target: AiMaskTarget,
    mask_size: u32,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<GeneratedMask, AiError> {
    let start = Instant::now();
    let expected_len = (src_width as usize)
        .saturating_mul(src_height as usize)
        .saturating_mul(4);
    if src_width == 0 || src_height == 0 || rgba16_srgb.len() < expected_len {
        return Err(AiError::Inference(
            "Invalid or empty input RGBA16 image buffer".to_owned(),
        ));
    }

    let (mask_w, mask_h) = compute_target_dims(src_width, src_height, mask_size);
    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();
    let (mean, std) = spec.normalization.mean_std();

    let (alpha_r8, engine_label) = match target {
        AiMaskTarget::Subject | AiMaskTarget::Background => {
            let (in_w, in_h) = resolve_input_hw(
                &guard.session,
                spec.input_width as usize,
                spec.input_height as usize,
            );
            let input_data = resize_rgba16_to_nchw_f32(
                rgba16_srgb,
                src_width as usize,
                src_height as usize,
                in_w,
                in_h,
                mean,
                std,
            );

            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], input_data)?;
            let outputs = guard
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| AiError::Inference(format!("{} run failed: {e}", spec.name)))?;

            if outputs.len() == 0 {
                return Err(AiError::Inference("Model returned zero outputs".to_owned()));
            }
            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
            drop(outputs);
            drop(guard);

            let (out_w, out_h, raw_map) = extract_single_channel_map(&shape, &data)?;
            let normalized = normalize_probability_map(raw_map);
            let resized = resize_f32_map_bilinear(&normalized, out_w, out_h, mask_w, mask_h);
            let mut alpha = quantize_u8(&resized);
            if target == AiMaskTarget::Background {
                for a in &mut alpha {
                    *a = 255u8.saturating_sub(*a);
                }
            }
            let label = if target == AiMaskTarget::Background {
                format!("ONNX {} Background • {provider}", spec.name)
            } else {
                format!("ONNX {} • {provider}", spec.name)
            };
            (alpha, label)
        }
        AiMaskTarget::Sky
        | AiMaskTarget::LandscapeMountains
        | AiMaskTarget::LandscapeWater
        | AiMaskTarget::LandscapeVegetation
        | AiMaskTarget::LandscapeArchitecture => {
            let (in_w, in_h) = resolve_input_hw(
                &guard.session,
                spec.input_width as usize,
                spec.input_height as usize,
            );
            let input_data = resize_rgba16_to_nchw_f32(
                rgba16_srgb,
                src_width as usize,
                src_height as usize,
                in_w,
                in_h,
                mean,
                std,
            );

            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], input_data)?;
            let outputs = guard
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| AiError::Inference(format!("{} run failed: {e}", spec.name)))?;

            if outputs.len() == 0 {
                return Err(AiError::Inference("Model returned zero outputs".to_owned()));
            }
            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
            drop(outputs);
            drop(guard);

            let (out_w, out_h, target_prob) = match target {
                AiMaskTarget::Sky => extract_sky_probability_map(&shape, &data)?,
                AiMaskTarget::LandscapeMountains => {
                    // ADE20K classes: mountain(16), rock(34), hill(68).
                    extract_ade20k_classes_probability_map(&shape, &data, &[16, 34, 68], true)?
                }
                AiMaskTarget::LandscapeWater => {
                    // ADE20K classes: water(21), sea(26), river(60), waterfall(113), lake(128).
                    extract_ade20k_classes_probability_map(
                        &shape,
                        &data,
                        &[21, 26, 60, 113, 128],
                        true,
                    )?
                }
                AiMaskTarget::LandscapeVegetation => {
                    // ADE20K classes: tree(4), grass(9), plant(17), field(29), flower(66), palm(72).
                    extract_ade20k_classes_probability_map(
                        &shape,
                        &data,
                        &[4, 9, 17, 29, 66, 72],
                        true,
                    )?
                }
                AiMaskTarget::LandscapeArchitecture => {
                    // ADE20K classes: wall(0), building(1), house(25), fence(32), skyscraper(48), bridge(61), tower(84).
                    extract_ade20k_classes_probability_map(
                        &shape,
                        &data,
                        &[0, 1, 25, 32, 48, 61, 84],
                        true,
                    )?
                }
                _ => unreachable!(),
            };
            let resized = resize_f32_map_bilinear(&target_prob, out_w, out_h, mask_w, mask_h);

            // Refine mask edges crisply against the full 3-channel RGB preview so both
            // chromatic and luminance boundaries snap tightly at up to 1024px.
            let rgb_guide = extract_rgb_preview(
                rgba16_srgb,
                src_width as usize,
                src_height as usize,
                mask_w,
                mask_h,
            );
            let radius = (mask_w.min(mask_h) / 64).clamp(4, 14);
            let refined = guided_filter_rgb(&rgb_guide, &resized, mask_w, mask_h, radius, 0.0015);

            (
                quantize_u8(&refined),
                format!("ONNX {} ({}) • {provider}", spec.name, target.short_label()),
            )
        }
        AiMaskTarget::Depth => {
            let (in_w, in_h) = resolve_input_hw(
                &guard.session,
                spec.input_width as usize,
                spec.input_height as usize,
            );
            let input_data = resize_rgba16_to_nchw_f32(
                rgba16_srgb,
                src_width as usize,
                src_height as usize,
                in_w,
                in_h,
                mean,
                std,
            );

            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], input_data)?;
            let outputs = guard
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| AiError::Inference(format!("{} run failed: {e}", spec.name)))?;

            if outputs.len() == 0 {
                return Err(AiError::Inference("Model returned zero outputs".to_owned()));
            }
            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
            drop(outputs);
            drop(guard);

            let (out_w, out_h, raw_depth) = extract_single_channel_map(&shape, &data)?;
            let normalized = normalize_percentile_2_98(raw_depth);
            let resized = resize_f32_map_bilinear(&normalized, out_w, out_h, mask_w, mask_h);

            // Light 3-channel RGB guided refinement keeps Lens Blur depth edges crisp along silhouettes.
            let rgb_guide = extract_rgb_preview(
                rgba16_srgb,
                src_width as usize,
                src_height as usize,
                mask_w,
                mask_h,
            );
            let radius = (mask_w.min(mask_h) / 80).clamp(3, 10);
            let refined = guided_filter_rgb(&rgb_guide, &resized, mask_w, mask_h, radius, 0.002);
            (
                quantize_u8(&refined),
                format!("ONNX {} • {provider}", spec.name),
            )
        }
    };

    let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
    debug!(
        "Generated {:?} mask ({}x{}) in {:.1} ms via {}",
        target, mask_w, mask_h, elapsed_ms, engine_label
    );

    Ok(GeneratedMask {
        target,
        width: mask_w as u32,
        height: mask_h as u32,
        alpha_r8,
        engine_label,
        elapsed_ms,
    })
}

/// Runs tiled neural photo denoising (`NAFNet-SIDD-width64` or `SCUNet-PSNR`) over a [`DecodedImage`].
///
/// Uses `512x512` tiles on NVIDIA CUDA / TensorRT-RTX and Apple Silicon WebGPU/Metal (and `256x256`
/// tiles on DirectML / Linux WebGPU / CoreML / CPU) with `32px` cosine-feathered overlap so
/// full-res 45–60 MP RAWs denoise seamlessly with bounded VRAM, then converts back to Linear
/// Rec.2020 and blends by `strength`.
pub fn infer_neural_denoise(
    decoded: &DecodedImage,
    strength: f32,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<DecodedImage, AiError> {
    let cancel = AtomicBool::new(false);
    infer_neural_denoise_with_progress(decoded, strength, spec, model_path, &cancel, |_, _| {})
}

/// Runs tiled neural photo denoising with cooperative cancellation and per-tile progress callbacks.
///
/// Backwards-compatible wrapper accepting a legacy [`ModelSpec`] (sRGB tiled restoration).
pub fn infer_neural_denoise_with_progress(
    decoded: &DecodedImage,
    strength: f32,
    spec: &ModelSpec,
    model_path: &Path,
    cancel: &AtomicBool,
    on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    let denoise_spec = DenoiseModelSpec {
        id: DenoiseModelId::Auto,
        name: spec.name.clone(),
        filename: spec.filename.clone(),
        approx_size_mb: spec.approx_size_mb,
        description: spec.description.clone(),
        download_url: spec.download_url.clone(),
        pipeline: DenoisePipelineKind::SrgbTiled,
        tile_size: spec.recommended_tile_size,
        tile_overlap: 32,
        requires_bayer: false,
        normalization: spec.normalization,
        license: spec.license.clone(),
    };
    infer_denoise_spec_with_progress(
        decoded,
        strength,
        &denoise_spec,
        model_path,
        cancel,
        on_progress,
    )
}

/// Dispatches tiled neural denoising across all supported RAW-native and sRGB pipelines:
/// - [`DenoisePipelineKind::RawForgeLinearRec2020Iso`] (Linear Rec.2020 FP16 + EXIF ISO cond)
/// - [`DenoisePipelineKind::PackedBayerJointDemosaic`] (4-ch Bayer RGGB joint demosaic + denoise)
/// - [`DenoisePipelineKind::LinearRec2020GainMatched`] (Linear Rec.2020 with gain matching)
/// - [`DenoisePipelineKind::SrgbTiled`] (Post-demosaic sRGB tiled restoration)
pub fn infer_denoise_spec_with_progress(
    decoded: &DecodedImage,
    strength: f32,
    spec: &DenoiseModelSpec,
    model_path: &Path,
    cancel: &AtomicBool,
    on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    match spec.pipeline {
        DenoisePipelineKind::RawForgeLinearRec2020Iso => {
            infer_rawforge_linear_denoise(decoded, strength, spec, model_path, cancel, on_progress)
        }
        DenoisePipelineKind::PackedBayerJointDemosaic => {
            infer_packed_bayer_denoise(decoded, strength, spec, model_path, cancel, on_progress)
        }
        DenoisePipelineKind::LinearRec2020GainMatched => {
            infer_linear_rec2020_denoise(decoded, strength, spec, model_path, cancel, on_progress)
        }
        DenoisePipelineKind::SrgbTiled => {
            infer_srgb_tiled_denoise(decoded, strength, spec, model_path, cancel, on_progress)
        }
    }
}

/// Builds the final denoised [`DecodedImage`] directly from an already-packed `rgba_f16` buffer,
/// avoiding an extra full-resolution Linear Rec.2020 `f32` intermediate allocation.
#[allow(clippy::too_many_arguments)]
fn finalize_denoised_rgba_f16(
    decoded: &DecodedImage,
    rgba_f16: Vec<u16>,
    spec: &DenoiseModelSpec,
    provider: &str,
    tile_grid: (usize, usize),
    tile_dims: (usize, usize),
    strength: f32,
    elapsed_ms: f32,
) -> DecodedImage {
    let backend_tag = format!("ONNX {} • {provider}", spec.name);
    let mut metadata = decoded.metadata.clone();
    metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
    metadata.decoder_backend = if metadata.decoder_backend.is_empty() {
        backend_tag.clone()
    } else if metadata.decoder_backend.contains(&backend_tag) {
        metadata.decoder_backend.clone()
    } else {
        format!("{} + {}", metadata.decoder_backend, backend_tag)
    };

    info!(
        "Neural denoised {} ({}x{}, {}x{} tiles @ {}x{}, strength={:.2}) in {:.1} ms via {}",
        metadata.display_name,
        decoded.width,
        decoded.height,
        tile_grid.0,
        tile_grid.1,
        tile_dims.0,
        tile_dims.1,
        strength,
        elapsed_ms,
        backend_tag
    );

    DecodedImage {
        width: decoded.width,
        height: decoded.height,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata,
    }
}

/// Sanitizes a single normalized ONNX output value into `[0.0, 1.0]`, replacing any
/// non-finite (`NaN`, `±Inf`) values with `0.0`.
#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Sanitizes a Linear Rec.2020 radiance channel for IEEE-754 `f16` packing (`[0.0, 65504.0]`).
#[inline]
fn sanitize_f16_bits(v: f32) -> u16 {
    let clean = if v.is_finite() {
        v.clamp(0.0, 65504.0)
    } else {
        0.0
    };
    f16::from_f32(clean).to_bits()
}

/// Guards least-squares per-tile scalar gain recovery in Linear Rec.2020 denoise against
/// non-finite, non-positive, or extreme outlier factors by requiring `gain.is_finite() && gain > 0.0`
/// and clamping positive finite gains to `[0.1, 10.0]` (falling back to `1.0` otherwise).
#[inline]
fn sanitize_denoise_gain(gain: f64) -> f64 {
    if gain.is_finite() && gain > 0.0 {
        gain.clamp(0.1, 10.0)
    } else {
        1.0
    }
}

/// Guards RawNIND / Okeinla Bayer least-squares gain recovery against non-finite, near-zero,
/// or runaway gains while preserving sign and real `~1e6`-scale unnormalized RawNIND outputs
/// (`|gain|` clamped to `[1e-9, 1e4]`, falling back to `1.0` if non-finite or `|gain| < 1e-12`).
#[inline]
fn sanitize_rawnind_gain(gain: f64) -> f64 {
    if !gain.is_finite() || gain.abs() < 1e-12 {
        return 1.0;
    }
    gain.signum() * gain.abs().clamp(1e-9, 1e4)
}

/// Computes the out-of-gamut / HDR linear-sRGB residual `v - clamp(v, 0, 1)` for a Linear
/// Rec.2020 pixel on the fly without allocating a separate full-resolution residual buffer.
#[inline]
fn linear_srgb_residual(rec: [f32; 3]) -> [f32; 3] {
    let lin_srgb = REC2020_TO_SRGB.mul_vec(rec);
    let res = |v: f32| {
        if v.is_finite() {
            v - v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    [res(lin_srgb[0]), res(lin_srgb[1]), res(lin_srgb[2])]
}

/// RawForge TreeNet pipeline: operates natively in scene-linear Rec.2020 FP16 with EXIF ISO
/// conditioning (`cond = min(effective_iso, 65535) / 6400`), preserving HDR highlights > 1.0.
fn infer_rawforge_linear_denoise(
    decoded: &DecodedImage,
    strength: f32,
    spec: &DenoiseModelSpec,
    model_path: &Path,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let strength = strength.clamp(0.0, 1.0);

    let orig_linear = decoded_to_linear_rec2020(decoded);
    if w == 0 || h == 0 || strength <= 1e-4 {
        let rgba_f16 = pack_linear_rec2020_f16(&orig_linear);
        let mut metadata = decoded.metadata.clone();
        metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
        return Ok(DecodedImage {
            width: decoded.width,
            height: decoded.height,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        });
    }

    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();

    // Resolve input slot indices for ("input", "cond") cleanly even if reordered.
    let (img_idx, cond_idx) = {
        let inputs = guard.session.inputs();
        let mut img_i = 0usize;
        let mut cond_i: Option<usize> = None;
        for (i, inp) in inputs.iter().enumerate() {
            let name = inp.name();
            if name == "cond" || name.contains("cond") {
                cond_i = Some(i);
            } else if name == "input" || i == 0 {
                img_i = i;
            }
        }
        (img_i, cond_i)
    };

    // TreeNet accepts dynamic HxW; use 512x512 on large-tile GPUs (Apple Silicon WebGPU / NVIDIA)
    // to reduce tile count by ~4x, and 256x256 elsewhere.
    let preferred_tile = if provider_supports_large_tiles(guard.provider) {
        spec.tile_size.max(512) as usize
    } else {
        spec.tile_size.max(64) as usize
    };
    let (tile_w, tile_h) = resolve_input_hw(&guard.session, preferred_tile, preferred_tile);
    let overlap_x = (spec.tile_overlap as usize).min(tile_w / 4);
    let overlap_y = (spec.tile_overlap as usize).min(tile_h / 4);
    let stride_x = (tile_w - overlap_x).max(1);
    let stride_y = (tile_h - overlap_y).max(1);

    // Effective EXIF ISO conditioning: scales smoothly around camera EXIF ISO (default 3200).
    let base_iso = decoded.metadata.iso.unwrap_or(3200).max(100) as f32;
    let effective_iso = (base_iso * (0.35 + 1.15 * strength)).clamp(100.0, 65535.0);
    let cond_scalar = effective_iso / 6400.0;

    let n = w * h;
    let xs = tile_starts(w, tile_w, stride_x);
    let ys = tile_starts(h, tile_h, stride_y);
    let total_tiles = xs.len() * ys.len();
    on_progress(0, total_tiles);

    let mut accum = vec![[0.0f32; 3]; n];
    let mut weight_sum = vec![0.0f32; n];
    let tile_hw = tile_w * tile_h;
    let mut completed_tiles = 0usize;

    for &ty in &ys {
        let valid_h = tile_h.min(h.saturating_sub(ty));
        let wy = make_tile_axis_weights(tile_h, overlap_y, ty > 0, ty + tile_h < h);

        for &tx in &xs {
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }

            let valid_w = tile_w.min(w.saturating_sub(tx));
            let wx = make_tile_axis_weights(tile_w, overlap_x, tx > 0, tx + tile_w < w);

            // Clamp Linear Rec.2020 inputs to [0, 1] on-the-fly per tile so no full-image
            // `lin_in` or `lin_residual` buffers are allocated alongside the accumulators.
            let mut tile_in = vec![0.0f32; 3 * tile_hw];
            for ly in 0..tile_h {
                let sy = (ty + ly).min(h - 1);
                let row_off = sy * w;
                let dst_row = ly * tile_w;
                for lx in 0..tile_w {
                    let sx = (tx + lx).min(w - 1);
                    let rec = orig_linear[row_off + sx];
                    let dst_idx = dst_row + lx;
                    tile_in[dst_idx] = rec[0].max(0.0).clamp(0.0, 1.0);
                    tile_in[tile_hw + dst_idx] = rec[1].max(0.0).clamp(0.0, 1.0);
                    tile_in[2 * tile_hw + dst_idx] = rec[2].max(0.0).clamp(0.0, 1.0);
                }
            }

            let input_tensor = create_input_tensor_at_index(
                &guard.session,
                img_idx,
                [1, 3, tile_h, tile_w],
                tile_in,
            )?;

            let outputs = if let Some(ci) = cond_idx {
                let cond_tensor = create_cond_tensor_at_index(&guard.session, ci, cond_scalar)?;
                let run_res = if img_idx < ci {
                    guard.session.run(ort::inputs![input_tensor, cond_tensor])
                } else {
                    guard.session.run(ort::inputs![cond_tensor, input_tensor])
                };
                run_res.map_err(|e| {
                    AiError::Inference(format!("{} tile run failed: {e}", spec.name))
                })?
            } else {
                guard.session.run(ort::inputs![input_tensor]).map_err(|e| {
                    AiError::Inference(format!("{} tile run failed: {e}", spec.name))
                })?
            };

            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "RawForge denoise model returned zero outputs".to_owned(),
                ));
            }
            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
            let (out_w, out_h) = validate_rgb_nchw_output(&shape, data.len())?;
            let out_hw = out_w * out_h;
            let copy_w = valid_w.min(out_w);
            let copy_h = valid_h.min(out_h);

            for (ly, &w_y) in wy.iter().enumerate().take(copy_h) {
                let dy = ty + ly;
                let dst_row = dy * w;
                let src_row = ly * out_w;
                for (lx, &w_x) in wx.iter().enumerate().take(copy_w) {
                    let dx = tx + lx;
                    let w_xy = w_x * w_y;
                    let s_idx = src_row + lx;
                    let d_idx = dst_row + dx;
                    let r = sanitize_unit(data[s_idx]);
                    let g = sanitize_unit(data[out_hw + s_idx]);
                    let b = sanitize_unit(data[2 * out_hw + s_idx]);
                    accum[d_idx][0] += r * w_xy;
                    accum[d_idx][1] += g * w_xy;
                    accum[d_idx][2] += b * w_xy;
                    weight_sum[d_idx] += w_xy;
                }
            }

            completed_tiles += 1;
            on_progress(completed_tiles, total_tiles);
        }
    }

    // Release session lock before parallel finalization.
    drop(guard);

    // Recompute HDR clamping residuals on-the-fly and pack directly into `rgba_f16` without
    // allocating an intermediate full-resolution `out_linear` buffer.
    let inv_strength = 1.0 - strength;
    let mut rgba_f16 = vec![0u16; n * 4];
    let one_f16 = f16::from_f32(1.0).to_bits();
    rgba_f16
        .par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(i, dst)| {
            let inv_w = 1.0 / weight_sum[i].max(1e-6);
            let orig = orig_linear[i];
            for c in 0..3 {
                let v = orig[c].max(0.0);
                let res = v - v.clamp(0.0, 1.0);
                let den = sanitize_unit(accum[i][c] * inv_w) + res;
                dst[c] = sanitize_f16_bits((orig[c] * inv_strength + den * strength).max(0.0));
            }
            dst[3] = one_f16;
        });

    drop(accum);
    drop(weight_sum);
    drop(orig_linear);

    Ok(finalize_denoised_rgba_f16(
        decoded,
        rgba_f16,
        spec,
        provider,
        (xs.len(), ys.len()),
        (tile_w, tile_h),
        strength,
        start.elapsed().as_secs_f32() * 1000.0,
    ))
}

/// True pre-demosaic Bayer RAW joint demosaic + denoise pipeline (`RawNIND Bayer`, `Okeinla 1.2 Bayer`).
///
/// Packs raw Bayer mosaic into 4 RGGB half-res channels `[1, 4, 512, 512]`, runs the network to
/// produce jointly demosaiced + denoised camera-RGB `[1, 3, 1024, 1024]`, recovers exact per-tile
/// scalar gain against valid interior CFA sites, and transforms into white-balanced Linear Rec.2020.
fn infer_packed_bayer_denoise(
    decoded: &DecodedImage,
    strength: f32,
    spec: &DenoiseModelSpec,
    model_path: &Path,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    let DecodedPixels::RawMosaic {
        samples,
        cfa,
        black_level,
        white_level,
        wb_coeffs,
        cam_to_rec2020,
    } = &decoded.pixels
    else {
        return Err(AiError::InvalidModel(format!(
            "{} requires an un-demosaiced Bayer RAW photo",
            spec.name
        )));
    };
    let CfaPattern::Bayer2x2(pattern) = cfa else {
        return Err(AiError::InvalidModel(format!(
            "{} only supports 2x2 Bayer CFA sensors",
            spec.name
        )));
    };

    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let strength = strength.clamp(0.0, 1.0);

    let orig_linear = decoded_to_linear_rec2020(decoded);
    if w < 2 || h < 2 || strength <= 1e-4 {
        let rgba_f16 = pack_linear_rec2020_f16(&orig_linear);
        let mut metadata = decoded.metadata.clone();
        metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
        return Ok(DecodedImage {
            width: decoded.width,
            height: decoded.height,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        });
    }

    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    // Locate the Red site offset within the 2x2 Bayer cell so packed tiles are RGGB-aligned.
    let (red_ox, red_oy) = (0usize..4)
        .find(|&idx| pattern[idx] == 0)
        .map(|idx| (idx % 2, idx / 2))
        .ok_or_else(|| AiError::InvalidModel("Bayer CFA pattern missing Red channel".to_owned()))?;

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();

    let default_packed = spec.tile_size.max(64) as usize;
    let (packed_w_tile, packed_h_tile) =
        resolve_input_hw(&guard.session, default_packed, default_packed);
    let packed_overlap_x = (spec.tile_overlap as usize).min(packed_w_tile / 4);
    let packed_overlap_y = (spec.tile_overlap as usize).min(packed_h_tile / 4);
    let packed_stride_x = (packed_w_tile - packed_overlap_x).max(1);
    let packed_stride_y = (packed_h_tile - packed_overlap_y).max(1);

    // Shift origin <= 0 while preserving Red parity so row/col 0 are always covered.
    let work_x0: isize = if red_ox == 0 { 0 } else { red_ox as isize - 2 };
    let work_y0: isize = if red_oy == 0 { 0 } else { red_oy as isize - 2 };
    let total_packed_w = ((w as isize - work_x0 + 1) / 2).max(1) as usize;
    let total_packed_h = ((h as isize - work_y0 + 1) / 2).max(1) as usize;

    let pxs = tile_starts(total_packed_w, packed_w_tile, packed_stride_x);
    let pys = tile_starts(total_packed_h, packed_h_tile, packed_stride_y);
    let total_tiles = pxs.len() * pys.len();
    on_progress(0, total_tiles);

    let n = w * h;
    let mut accum = vec![[0.0f32; 3]; n];
    let mut weight_sum = vec![0.0f32; n];
    let packed_hw = packed_w_tile * packed_h_tile;
    let mut completed_tiles = 0usize;

    for &py_start in &pys {
        let sensor_origin_y = work_y0 + 2 * py_start as isize;
        let has_top = py_start > 0;
        let has_bottom = py_start + packed_h_tile < total_packed_h;

        for &px_start in &pxs {
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }

            let sensor_origin_x = work_x0 + 2 * px_start as isize;
            let has_left = px_start > 0;
            let has_right = px_start + packed_w_tile < total_packed_w;

            // Pack [1, 4, packed_h_tile, packed_w_tile] in RGGB channel order without WB.
            let mut tile_in = vec![0.0f32; 4 * packed_hw];
            for py in 0..packed_h_tile {
                let y0 = sensor_origin_y + 2 * py as isize;
                let row_dst = py * packed_w_tile;
                for px in 0..packed_w_tile {
                    let x0 = sensor_origin_x + 2 * px as isize;
                    let dst_idx = row_dst + px;
                    for k in 0..4usize {
                        let dx = (k & 1) as isize;
                        let dy = ((k >> 1) & 1) as isize;
                        let sx = mirror_coord(x0 + dx, w);
                        let sy = mirror_coord(y0 + dy, h);
                        let c = (cfa.color_at(sx, sy) as usize).min(2);
                        let bl = black_level[c];
                        let wl = white_level[c].max(bl + 1.0);
                        let raw_v = samples.get(sy * w + sx).copied().unwrap_or(0) as f32;
                        tile_in[k * packed_hw + dst_idx] = ((raw_v - bl) / (wl - bl)).max(0.0);
                    }
                }
            }

            let input_tensor = create_input_tensor_for_session(
                &guard.session,
                [1, 4, packed_h_tile, packed_w_tile],
                tile_in.clone(),
            )?;
            let outputs = guard.session.run(ort::inputs![input_tensor]).map_err(|e| {
                AiError::Inference(format!("{} Bayer tile run failed: {e}", spec.name))
            })?;

            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "Bayer denoise model returned zero outputs".to_owned(),
                ));
            }
            let (shape, mut data) = extract_tensor_as_f32(&outputs[0])?;
            let (out_w, out_h) = validate_rgb_nchw_output(&shape, data.len())?;
            if out_w != packed_w_tile * 2 || out_h != packed_h_tile * 2 {
                return Err(AiError::Inference(format!(
                    "{} returned {}x{} output for {}x{} packed Bayer input",
                    spec.name, out_w, out_h, packed_w_tile, packed_h_tile
                )));
            }

            // Compute interior non-mirrored packed bounds for accurate least-squares gain recovery.
            let valid_left = if sensor_origin_x < 0 {
                ((-sensor_origin_x + 1) / 2) as usize
            } else {
                0
            };
            let valid_top = if sensor_origin_y < 0 {
                ((-sensor_origin_y + 1) / 2) as usize
            } else {
                0
            };
            let valid_right =
                (((w as isize - sensor_origin_x) / 2).max(0) as usize).min(packed_w_tile);
            let valid_bottom =
                (((h as isize - sensor_origin_y) / 2).max(0) as usize).min(packed_h_tile);

            recover_rawnind_gain(
                &tile_in,
                &mut data,
                packed_w_tile,
                packed_h_tile,
                (valid_left, valid_top, valid_right, valid_bottom),
            )?;

            let wx = make_tile_axis_weights(out_w, packed_overlap_x * 2, has_left, has_right);
            let wy = make_tile_axis_weights(out_h, packed_overlap_y * 2, has_top, has_bottom);
            let out_hw = out_w * out_h;

            let wb3 = [wb_coeffs[0], wb_coeffs[1], wb_coeffs[2]];
            for (ly, &w_y) in wy.iter().enumerate() {
                let sy = sensor_origin_y + ly as isize;
                if sy < 0 || sy >= h as isize {
                    continue;
                }
                let dst_row = sy as usize * w;
                let src_row = ly * out_w;
                let py_cell = (ly / 2).min(packed_h_tile - 1);
                let cell_row = py_cell * packed_w_tile;
                for (lx, &w_x) in wx.iter().enumerate() {
                    let sx = sensor_origin_x + lx as isize;
                    if sx < 0 || sx >= w as isize {
                        continue;
                    }
                    let w_xy = w_x * w_y;
                    let s_idx = src_row + lx;
                    let d_idx = dst_row + sx as usize;
                    let px_cell = (lx / 2).min(packed_w_tile - 1);
                    let p_idx = cell_row + px_cell;
                    let raw_max = [
                        tile_in[p_idx],
                        tile_in[packed_hw + p_idx].max(tile_in[2 * packed_hw + p_idx]),
                        tile_in[3 * packed_hw + p_idx],
                    ];
                    let cam_raw = [
                        data[s_idx].max(0.0),
                        data[out_hw + s_idx].max(0.0),
                        data[2 * out_hw + s_idx].max(0.0),
                    ];
                    let cam_wb = apply_wb_and_highlight_reconstruction(cam_raw, raw_max, wb3);
                    let rec = cam_to_rec2020.mul_vec(cam_wb);
                    accum[d_idx][0] += rec[0].max(0.0) * w_xy;
                    accum[d_idx][1] += rec[1].max(0.0) * w_xy;
                    accum[d_idx][2] += rec[2].max(0.0) * w_xy;
                    weight_sum[d_idx] += w_xy;
                }
            }

            completed_tiles += 1;
            on_progress(completed_tiles, total_tiles);
        }
    }

    // Release session lock before parallel finalization.
    drop(guard);

    let inv_strength = 1.0 - strength;
    let mut rgba_f16 = vec![0u16; n * 4];
    let one_f16 = f16::from_f32(1.0).to_bits();
    rgba_f16
        .par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(i, dst)| {
            let orig = orig_linear[i];
            let den = if weight_sum[i] > 1e-6 {
                let inv_w = 1.0 / weight_sum[i];
                [
                    (accum[i][0] * inv_w).max(0.0),
                    (accum[i][1] * inv_w).max(0.0),
                    (accum[i][2] * inv_w).max(0.0),
                ]
            } else {
                orig
            };
            dst[0] = sanitize_f16_bits((orig[0] * inv_strength + den[0] * strength).max(0.0));
            dst[1] = sanitize_f16_bits((orig[1] * inv_strength + den[1] * strength).max(0.0));
            dst[2] = sanitize_f16_bits((orig[2] * inv_strength + den[2] * strength).max(0.0));
            dst[3] = one_f16;
        });

    drop(accum);
    drop(weight_sum);
    drop(orig_linear);

    Ok(finalize_denoised_rgba_f16(
        decoded,
        rgba_f16,
        spec,
        provider,
        (pxs.len(), pys.len()),
        (packed_w_tile * 2, packed_h_tile * 2),
        strength,
        start.elapsed().as_secs_f32() * 1000.0,
    ))
}

/// Least-squares per-tile gain recovery for RawNIND / Okeinla Bayer outputs against un-clipped
/// interior CFA sites (`R`, `G1`, `G2`, `B`).
pub(crate) fn recover_rawnind_gain(
    packed_input: &[f32],
    model_output: &mut [f32],
    packed_w: usize,
    packed_h: usize,
    valid_bounds: (usize, usize, usize, usize),
) -> Result<f64, AiError> {
    if !model_output.iter().all(|v| v.is_finite()) {
        return Err(AiError::Inference(
            "Bayer denoiser produced non-finite output".to_owned(),
        ));
    }
    let (left, top, right, bottom) = valid_bounds;
    let packed_plane = packed_w * packed_h;
    let out_w = packed_w * 2;
    let out_plane = out_w * (packed_h * 2);
    const CHANNELS: [usize; 4] = [0, 1, 1, 2];

    let mut numerator = 0.0f64;
    let mut denominator = 0.0f64;
    let mut valid_samples = 0usize;

    for (k, &ch) in CHANNELS.iter().enumerate() {
        let dx = k & 1;
        let dy = k >> 1;
        for py in top..bottom {
            let model_y = 2 * py + dy;
            for px in left..right {
                let src = packed_input[k * packed_plane + py * packed_w + px];
                if !src.is_finite() || src <= 0.001 || src >= 0.90 {
                    continue;
                }
                let model_x = 2 * px + dx;
                let pred = model_output[ch * out_plane + model_y * out_w + model_x] as f64;
                numerator += pred * (src as f64);
                denominator += pred * pred;
                valid_samples += 1;
            }
        }
    }

    if valid_samples < 16 || denominator <= 1e-18 {
        return Ok(1.0);
    }
    let gain = sanitize_rawnind_gain(numerator / denominator);

    for v in model_output.iter_mut() {
        *v = ((*v as f64) * gain) as f32;
    }
    Ok(gain)
}

/// Linear Rec.2020 gain-matched pipeline (`Okeinla 1.2 Linear` — supports Bayer, X-Trans, and Linear DNGs).
fn infer_linear_rec2020_denoise(
    decoded: &DecodedImage,
    strength: f32,
    spec: &DenoiseModelSpec,
    model_path: &Path,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let strength = strength.clamp(0.0, 1.0);

    let orig_linear = decoded_to_linear_rec2020(decoded);
    if w == 0 || h == 0 || strength <= 1e-4 {
        let rgba_f16 = pack_linear_rec2020_f16(&orig_linear);
        let mut metadata = decoded.metadata.clone();
        metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
        return Ok(DecodedImage {
            width: decoded.width,
            height: decoded.height,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        });
    }

    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();

    let default_tile = spec.tile_size.max(64) as usize;
    let (tile_w, tile_h) = resolve_input_hw(&guard.session, default_tile, default_tile);
    let overlap_x = (spec.tile_overlap as usize).min(tile_w / 4);
    let overlap_y = (spec.tile_overlap as usize).min(tile_h / 4);
    let stride_x = (tile_w - overlap_x).max(1);
    let stride_y = (tile_h - overlap_y).max(1);

    let n = w * h;
    let xs = tile_starts(w, tile_w, stride_x);
    let ys = tile_starts(h, tile_h, stride_y);
    let total_tiles = xs.len() * ys.len();
    on_progress(0, total_tiles);

    let mut accum = vec![[0.0f32; 3]; n];
    let mut weight_sum = vec![0.0f32; n];
    let tile_hw = tile_w * tile_h;
    let mut completed_tiles = 0usize;

    for &ty in &ys {
        let valid_h = tile_h.min(h.saturating_sub(ty));
        let wy = make_tile_axis_weights(tile_h, overlap_y, ty > 0, ty + tile_h < h);

        for &tx in &xs {
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }

            let valid_w = tile_w.min(w.saturating_sub(tx));
            let wx = make_tile_axis_weights(tile_w, overlap_x, tx > 0, tx + tile_w < w);

            // Clamp Linear Rec.2020 inputs to [0, 1] on-the-fly per tile so no full-image
            // `lin_in` or `lin_residual` buffers are allocated alongside the accumulators.
            let mut tile_in = vec![0.0f32; 3 * tile_hw];
            for ly in 0..tile_h {
                let sy = (ty + ly).min(h - 1);
                let row_off = sy * w;
                let dst_row = ly * tile_w;
                for lx in 0..tile_w {
                    let sx = (tx + lx).min(w - 1);
                    let rec = orig_linear[row_off + sx];
                    let dst_idx = dst_row + lx;
                    tile_in[dst_idx] = rec[0].max(0.0).clamp(0.0, 1.0);
                    tile_in[tile_hw + dst_idx] = rec[1].max(0.0).clamp(0.0, 1.0);
                    tile_in[2 * tile_hw + dst_idx] = rec[2].max(0.0).clamp(0.0, 1.0);
                }
            }

            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, tile_h, tile_w], tile_in)?;
            let outputs = guard
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| AiError::Inference(format!("{} tile run failed: {e}", spec.name)))?;

            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "Linear denoise model returned zero outputs".to_owned(),
                ));
            }
            let (shape, mut data) = extract_tensor_as_f32(&outputs[0])?;
            let (out_w, out_h) = validate_rgb_nchw_output(&shape, data.len())?;
            let out_hw = out_w * out_h;
            let copy_w = valid_w.min(out_w);
            let copy_h = valid_h.min(out_h);

            // Match output scalar gain to input linear radiance over valid interior pixels.
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            let mut cnt = 0usize;
            for c in 0..3usize {
                for ly in 0..copy_h {
                    let row_off = (ty + ly) * w;
                    for lx in 0..copy_w {
                        let s = orig_linear[row_off + tx + lx][c].max(0.0).clamp(0.0, 1.0);
                        if s > 0.001 && s < 0.999 {
                            let p = data[c * out_hw + ly * out_w + lx] as f64;
                            if p.is_finite() {
                                num += p * (s as f64);
                                den += p * p;
                                cnt += 1;
                            }
                        }
                    }
                }
            }
            let gain = if cnt >= 16 && den > 1e-18 {
                sanitize_denoise_gain(num / den)
            } else {
                1.0
            };
            if (gain - 1.0).abs() > 1e-4 {
                for v in &mut data {
                    *v = ((*v as f64) * gain) as f32;
                }
            }

            for (ly, &w_y) in wy.iter().enumerate().take(copy_h) {
                let dy = ty + ly;
                let dst_row = dy * w;
                let src_row = ly * out_w;
                for (lx, &w_x) in wx.iter().enumerate().take(copy_w) {
                    let dx = tx + lx;
                    let w_xy = w_x * w_y;
                    let s_idx = src_row + lx;
                    let d_idx = dst_row + dx;
                    accum[d_idx][0] += sanitize_unit(data[s_idx]) * w_xy;
                    accum[d_idx][1] += sanitize_unit(data[out_hw + s_idx]) * w_xy;
                    accum[d_idx][2] += sanitize_unit(data[2 * out_hw + s_idx]) * w_xy;
                    weight_sum[d_idx] += w_xy;
                }
            }

            completed_tiles += 1;
            on_progress(completed_tiles, total_tiles);
        }
    }

    // Release session lock before parallel finalization.
    drop(guard);

    // Recompute HDR clamping residuals on-the-fly and pack directly into `rgba_f16` without
    // allocating an intermediate full-resolution `out_linear` buffer.
    let inv_strength = 1.0 - strength;
    let mut rgba_f16 = vec![0u16; n * 4];
    let one_f16 = f16::from_f32(1.0).to_bits();
    rgba_f16
        .par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(i, dst)| {
            let inv_w = 1.0 / weight_sum[i].max(1e-6);
            let orig = orig_linear[i];
            for c in 0..3 {
                let v = orig[c].max(0.0);
                let res = v - v.clamp(0.0, 1.0);
                let den = sanitize_unit(accum[i][c] * inv_w) + res;
                dst[c] = sanitize_f16_bits((orig[c] * inv_strength + den * strength).max(0.0));
            }
            dst[3] = one_f16;
        });

    drop(accum);
    drop(weight_sum);
    drop(orig_linear);

    Ok(finalize_denoised_rgba_f16(
        decoded,
        rgba_f16,
        spec,
        provider,
        (xs.len(), ys.len()),
        (tile_w, tile_h),
        strength,
        start.elapsed().as_secs_f32() * 1000.0,
    ))
}

/// Post-demosaic sRGB `[0, 1]` tiled restoration pipeline (`SCUNet-GAN`, `NAFNet-SIDD-w64`, `SCUNet-PSNR`).
fn infer_srgb_tiled_denoise(
    decoded: &DecodedImage,
    strength: f32,
    spec: &DenoiseModelSpec,
    model_path: &Path,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let strength = strength.clamp(0.0, 1.0);

    let orig_linear = decoded_to_linear_rec2020(decoded);
    if w == 0 || h == 0 || strength <= 1e-4 {
        let rgba_f16 = pack_linear_rec2020_f16(&orig_linear);
        let mut metadata = decoded.metadata.clone();
        metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
        return Ok(DecodedImage {
            width: decoded.width,
            height: decoded.height,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        });
    }

    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();

    let default_tile = if cfg!(target_os = "macos") && guard.provider == AiExecutionProvider::WebGpu
    {
        // Apple Silicon unified memory + Dawn/Metal GPU benefits from 512x512 tiles across both
        // NAFNet and SCUNet (4x fewer tiles/seams and higher pixel throughput than 256x256).
        spec.tile_size.max(512) as usize
    } else if spec.tile_size > 256 && !provider_supports_large_tiles(guard.provider) {
        256
    } else {
        spec.tile_size.max(64) as usize
    };
    let (tile_w, tile_h) = resolve_input_hw(&guard.session, default_tile, default_tile);
    let overlap_x = (spec.tile_overlap as usize).min(tile_w / 4);
    let overlap_y = (spec.tile_overlap as usize).min(tile_h / 4);
    let stride_x = (tile_w - overlap_x).max(1);
    let stride_y = (tile_h - overlap_y).max(1);

    let n = w * h;
    let xs = tile_starts(w, tile_w, stride_x);
    let ys = tile_starts(h, tile_h, stride_y);
    let total_tiles = xs.len() * ys.len();
    on_progress(0, total_tiles);

    let mut accum = vec![[0.0f32; 3]; n];
    let mut weight_sum = vec![0.0f32; n];
    let tile_hw = tile_w * tile_h;
    let (mean, std) = spec.normalization.mean_std();
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];
    let mut completed_tiles = 0usize;

    for &ty in &ys {
        let valid_h = tile_h.min(h.saturating_sub(ty));
        let wy = make_tile_axis_weights(tile_h, overlap_y, ty > 0, ty + tile_h < h);

        for &tx in &xs {
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }

            let valid_w = tile_w.min(w.saturating_sub(tx));
            let wx = make_tile_axis_weights(tile_w, overlap_x, tx > 0, tx + tile_w < w);

            // Convert Linear Rec.2020 -> sRGB on-the-fly per tile and pack into [1, 3, tile_h, tile_w]
            // NCHW with clamp-to-edge padding, avoiding full-image `srgb_in`/`srgb_residual` buffers.
            let mut tile_in = vec![0.0f32; 3 * tile_hw];
            for ly in 0..tile_h {
                let sy = (ty + ly).min(h - 1);
                let row_off = sy * w;
                let dst_row = ly * tile_w;
                for lx in 0..tile_w {
                    let sx = (tx + lx).min(w - 1);
                    let lin_srgb = REC2020_TO_SRGB.mul_vec(orig_linear[row_off + sx]);
                    let px = [
                        linear_to_srgb(sanitize_unit(lin_srgb[0])),
                        linear_to_srgb(sanitize_unit(lin_srgb[1])),
                        linear_to_srgb(sanitize_unit(lin_srgb[2])),
                    ];
                    let dst_idx = dst_row + lx;
                    tile_in[dst_idx] = (px[0] - mean[0]) * inv_std[0];
                    tile_in[tile_hw + dst_idx] = (px[1] - mean[1]) * inv_std[1];
                    tile_in[2 * tile_hw + dst_idx] = (px[2] - mean[2]) * inv_std[2];
                }
            }

            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, tile_h, tile_w], tile_in)?;
            let outputs = guard
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| AiError::Inference(format!("{} tile run failed: {e}", spec.name)))?;

            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "Denoise model returned zero outputs".to_owned(),
                ));
            }
            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;

            let (out_w, out_h) = validate_rgb_nchw_output(&shape, data.len())?;
            let out_hw = out_w * out_h;
            let copy_w = valid_w.min(out_w);
            let copy_h = valid_h.min(out_h);

            for (ly, &w_y) in wy.iter().enumerate().take(copy_h) {
                let dy = ty + ly;
                let dst_row = dy * w;
                let src_row = ly * out_w;
                for (lx, &w_x) in wx.iter().enumerate().take(copy_w) {
                    let dx = tx + lx;
                    let w_xy = w_x * w_y;
                    let s_idx = src_row + lx;
                    let d_idx = dst_row + dx;
                    let r = sanitize_unit(data[s_idx]);
                    let g = sanitize_unit(data[out_hw + s_idx]);
                    let b = sanitize_unit(data[2 * out_hw + s_idx]);
                    accum[d_idx][0] += r * w_xy;
                    accum[d_idx][1] += g * w_xy;
                    accum[d_idx][2] += b * w_xy;
                    weight_sum[d_idx] += w_xy;
                }
            }

            completed_tiles += 1;
            on_progress(completed_tiles, total_tiles);
        }
    }

    // Release session lock before parallel finalization.
    drop(guard);

    // Normalize blended tiles, recompute HDR/wide-gamut residuals on-the-fly, convert denoised
    // sRGB -> Linear Rec.2020, blend by strength, and pack directly into `rgba_f16`.
    let inv_strength = 1.0 - strength;
    let mut rgba_f16 = vec![0u16; n * 4];
    let one_f16 = f16::from_f32(1.0).to_bits();
    rgba_f16
        .par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(i, dst)| {
            let inv_w = 1.0 / weight_sum[i].max(1e-6);
            let den_srgb = [
                sanitize_unit(accum[i][0] * inv_w),
                sanitize_unit(accum[i][1] * inv_w),
                sanitize_unit(accum[i][2] * inv_w),
            ];
            let orig = orig_linear[i];
            let res = linear_srgb_residual(orig);
            let den_lin_srgb = [
                srgb_to_linear(den_srgb[0]) + res[0],
                srgb_to_linear(den_srgb[1]) + res[1],
                srgb_to_linear(den_srgb[2]) + res[2],
            ];
            let den_rec = SRGB_TO_REC2020.mul_vec(den_lin_srgb);
            dst[0] = sanitize_f16_bits((orig[0] * inv_strength + den_rec[0] * strength).max(0.0));
            dst[1] = sanitize_f16_bits((orig[1] * inv_strength + den_rec[1] * strength).max(0.0));
            dst[2] = sanitize_f16_bits((orig[2] * inv_strength + den_rec[2] * strength).max(0.0));
            dst[3] = one_f16;
        });

    drop(accum);
    drop(weight_sum);
    drop(orig_linear);

    Ok(finalize_denoised_rgba_f16(
        decoded,
        rgba_f16,
        spec,
        provider,
        (xs.len(), ys.len()),
        (tile_w, tile_h),
        strength,
        start.elapsed().as_secs_f32() * 1000.0,
    ))
}

/// Bilinearly resizes an sRGB `RGBA16` image to `[1, 3, dst_h, dst_w]` normalized NCHW `f32`.
fn resize_rgba16_to_nchw_f32(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let hw = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * hw];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    let inv_u16 = 1.0 / 65535.0;
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];

    let (ch0, rest) = out.split_at_mut(hw);
    let (ch1, ch2) = rest.split_at_mut(hw);

    ch0.par_chunks_exact_mut(dst_w)
        .zip(ch1.par_chunks_exact_mut(dst_w))
        .zip(ch2.par_chunks_exact_mut(dst_w))
        .enumerate()
        .for_each(|(y, ((row_r, row_g), row_b))| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;

            let src_row0 = y0 * src_w;
            let src_row1 = y1 * src_w;

            for x in 0..dst_w {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;

                let i00 = (src_row0 + x0) * 4;
                let i10 = (src_row0 + x1) * 4;
                let i01 = (src_row1 + x0) * 4;
                let i11 = (src_row1 + x1) * 4;

                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;

                let r = (rgba16_srgb[i00] as f32 * w00
                    + rgba16_srgb[i10] as f32 * w10
                    + rgba16_srgb[i01] as f32 * w01
                    + rgba16_srgb[i11] as f32 * w11)
                    * inv_u16;
                let g = (rgba16_srgb[i00 + 1] as f32 * w00
                    + rgba16_srgb[i10 + 1] as f32 * w10
                    + rgba16_srgb[i01 + 1] as f32 * w01
                    + rgba16_srgb[i11 + 1] as f32 * w11)
                    * inv_u16;
                let b = (rgba16_srgb[i00 + 2] as f32 * w00
                    + rgba16_srgb[i10 + 2] as f32 * w10
                    + rgba16_srgb[i01 + 2] as f32 * w01
                    + rgba16_srgb[i11 + 2] as f32 * w11)
                    * inv_u16;

                row_r[x] = (r - mean[0]) * inv_std[0];
                row_g[x] = (g - mean[1]) * inv_std[1];
                row_b[x] = (b - mean[2]) * inv_std[2];
            }
        });

    out
}

/// Resizes a binary/soft inpainting mask from `(src_w, src_h)` to `(dst_w, dst_h)`.
///
/// Uses area max-pooling whenever downsampling along either axis so thin 1–3 px strokes
/// (wires, power lines, hair strands) are never erased by bilinear averaging.
fn resize_mask_maxpool_or_bilinear(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    if src_w <= dst_w && src_h <= dst_h {
        return resize_f32_map_bilinear(src, src_w, src_h, dst_w, dst_h);
    }

    let mut out = vec![0.0f32; dst_w * dst_h];
    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let y0 = (y * src_h) / dst_h;
            let y1 = ((y + 1) * src_h).div_ceil(dst_h).max(y0 + 1).min(src_h);
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let x0 = (x * src_w) / dst_w;
                let x1 = ((x + 1) * src_w).div_ceil(dst_w).max(x0 + 1).min(src_w);
                let mut max_v = 0.0f32;
                for sy in y0..y1 {
                    let row_off = sy * src_w;
                    for sx in x0..x1 {
                        let v = src[row_off + sx];
                        if v.is_finite() && v > max_v {
                            max_v = v;
                        }
                    }
                }
                *dst = max_v.clamp(0.0, 1.0);
            }
        });
    out
}

/// Bilinearly resizes a single-channel `f32` map from `(src_w, src_h)` to `(dst_w, dst_h)`.
fn resize_f32_map_bilinear(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    for y in 0..dst_h {
        let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;
        let r0 = y0 * src_w;
        let r1 = y1 * src_w;
        let dst_row = y * dst_w;

        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let v = src[r0 + x0] * (wx0 * wy0)
                + src[r0 + x1] * (wx * wy0)
                + src[r1 + x0] * (wx0 * wy)
                + src[r1 + x1] * (wx * wy);
            out[dst_row + x] = v.clamp(0.0, 1.0);
        }
    }

    out
}

/// Extracts `(width, height, slice)` for a single-channel 2D/3D/4D output tensor (`[H, W]`,
/// `[1, H, W]`, or `[1, 1, H, W]`).
fn extract_single_channel_map<'a>(
    shape: &[i64],
    data: &'a [f32],
) -> Result<(usize, usize, &'a [f32]), AiError> {
    let (h, w) = match shape.len() {
        4 => (shape[2], shape[3]),
        3 => (shape[1], shape[2]),
        2 => (shape[0], shape[1]),
        _ => {
            return Err(AiError::Inference(format!(
                "Unexpected output tensor rank {} (shape {:?})",
                shape.len(),
                shape
            )));
        }
    };

    if h <= 0 || w <= 0 {
        return Err(AiError::Inference(format!(
            "Invalid output tensor spatial dims: {:?})",
            shape
        )));
    }
    let (w, h) = (w as usize, h as usize);
    let hw = w * h;
    if data.len() < hw {
        return Err(AiError::Inference(format!(
            "Output tensor buffer too small: got {}, expected at least {}",
            data.len(),
            hw
        )));
    }
    Ok((w, h, &data[..hw]))
}

/// Extracts per-pixel sky probability from either a multi-class ADE20K logits tensor
/// `[1, C, H, W]` (`C >= 3`, taking softmax probability of class `2 = sky`) or a single-channel
/// binary sky mask `[1, 1, H, W]` / `[1, H, W]`.
fn extract_sky_probability_map(
    shape: &[i64],
    data: &[f32],
) -> Result<(usize, usize, Vec<f32>), AiError> {
    if shape.len() == 4 && shape[1] >= 3 {
        let classes = shape[1] as usize;
        let h = shape[2];
        let w = shape[3];
        if h <= 0 || w <= 0 {
            return Err(AiError::Inference(format!(
                "Invalid SegFormer output dims: {:?}",
                shape
            )));
        }
        let (w, h) = (w as usize, h as usize);
        let hw = w * h;
        if data.len() < classes * hw {
            return Err(AiError::Inference(format!(
                "SegFormer output buffer too small: got {}, expected {}",
                data.len(),
                classes * hw
            )));
        }

        const ADE20K_SKY_CLASS: usize = 2;
        let mut probs = vec![0.0f32; hw];
        probs.par_iter_mut().enumerate().for_each(|(idx, dst)| {
            let mut max_logit = f32::NEG_INFINITY;
            for c in 0..classes {
                let v = data[c * hw + idx];
                if v.is_finite() && v > max_logit {
                    max_logit = v;
                }
            }
            if !max_logit.is_finite() {
                *dst = 0.0;
                return;
            }
            let mut sum_exp = 0.0f32;
            for c in 0..classes {
                let v = data[c * hw + idx];
                if v.is_finite() {
                    sum_exp += (v - max_logit).exp();
                }
            }
            let sky_logit = data[ADE20K_SKY_CLASS * hw + idx];
            if sky_logit.is_finite() && sum_exp > 0.0 {
                *dst = ((sky_logit - max_logit).exp() / sum_exp).clamp(0.0, 1.0);
            } else {
                *dst = 0.0;
            }
        });

        Ok((w, h, probs))
    } else {
        let (w, h, slice) = extract_single_channel_map(shape, data)?;
        Ok((w, h, normalize_probability_map(slice)))
    }
}

/// Sums softmax probabilities across a set of ADE20K class indices from a `[1, C, H, W]`
/// SegFormer logits tensor (`C >= 130`), optionally suppressing sky (class `2`) bleed.
fn extract_ade20k_classes_probability_map(
    shape: &[i64],
    data: &[f32],
    target_classes: &[usize],
    suppress_sky: bool,
) -> Result<(usize, usize, Vec<f32>), AiError> {
    if shape.len() != 4 || shape[1] < 130 {
        return Err(AiError::Inference(format!(
            "Landscape semantic classes require a 150-class ADE20K SegFormer model, got shape {:?}",
            shape
        )));
    }
    let classes = shape[1] as usize;
    let h = shape[2];
    let w = shape[3];
    if h <= 0 || w <= 0 {
        return Err(AiError::Inference(format!(
            "Invalid SegFormer output dims: {:?}",
            shape
        )));
    }
    let (w, h) = (w as usize, h as usize);
    let hw = w * h;
    if data.len() < classes * hw {
        return Err(AiError::Inference(format!(
            "SegFormer output buffer too small: got {}, expected {}",
            data.len(),
            classes * hw
        )));
    }

    const ADE20K_SKY_CLASS: usize = 2;
    let mut probs = vec![0.0f32; hw];
    probs.par_iter_mut().enumerate().for_each(|(idx, dst)| {
        let mut max_logit = f32::NEG_INFINITY;
        for c in 0..classes {
            let v = data[c * hw + idx];
            if v.is_finite() && v > max_logit {
                max_logit = v;
            }
        }
        if !max_logit.is_finite() {
            *dst = 0.0;
            return;
        }
        let mut sum_exp = 0.0f32;
        for c in 0..classes {
            let v = data[c * hw + idx];
            if v.is_finite() {
                sum_exp += (v - max_logit).exp();
            }
        }
        if sum_exp <= 0.0 {
            *dst = 0.0;
            return;
        }
        let mut target_exp = 0.0f32;
        for &c in target_classes {
            if c < classes {
                let v = data[c * hw + idx];
                if v.is_finite() {
                    target_exp += (v - max_logit).exp();
                }
            }
        }
        let mut p = (target_exp / sum_exp).clamp(0.0, 1.0);
        if suppress_sky && ADE20K_SKY_CLASS < classes {
            let sv = data[ADE20K_SKY_CLASS * hw + idx];
            if sv.is_finite() {
                let sky_p = ((sv - max_logit).exp() / sum_exp).clamp(0.0, 1.0);
                p *= 1.0 - sky_p;
            }
        }
        *dst = p.clamp(0.0, 1.0);
    });

    Ok((w, h, probs))
}

/// Normalizes raw mask predictions into `[0, 1]`: applies exact sigmoid `1 / (1 + exp(-v))`
/// when values fall outside `[-0.05, 1.05]` (unbounded logits such as BiRefNet-Lite / BEN2),
/// and passes calibrated `[0, 1]` probabilities (such as RMBG-1.4) through cleanly.
pub(crate) fn normalize_probability_map(raw: &[f32]) -> Vec<f32> {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in raw {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }

    if !min_v.is_finite() || !max_v.is_finite() {
        return vec![0.0; raw.len()];
    }

    if min_v < -0.05 || max_v > 1.05 {
        raw.iter()
            .map(|&v| {
                if v.is_finite() {
                    1.0 / (1.0 + (-v.clamp(-40.0, 40.0)).exp())
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        raw.iter()
            .map(|&v| {
                if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// Normalizes a continuous depth map using 2nd–98th percentile bounds so outliers
/// never crush the mid-range depth gradient.
fn normalize_percentile_2_98(raw: &[f32]) -> Vec<f32> {
    let mut finite: Vec<f32> = raw.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return vec![0.0; raw.len()];
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let n = finite.len();
    let lo = finite[(n as f32 * 0.02) as usize];
    let hi = finite[((n as f32 * 0.98) as usize).min(n.saturating_sub(1))];
    let span = hi - lo;

    if span > 1e-5 {
        raw.iter()
            .map(|&v| {
                if v.is_finite() {
                    ((v - lo) / span).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        vec![0.5; raw.len()]
    }
}

fn validate_rgb_nchw_output(shape: &[i64], data_len: usize) -> Result<(usize, usize), AiError> {
    if shape.len() != 4 || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0 {
        return Err(AiError::Inference(format!(
            "Expected [1, 3, H, W] RGB denoise output, got {:?}",
            shape
        )));
    }
    let h = shape[2] as usize;
    let w = shape[3] as usize;
    if data_len < 3 * h * w {
        return Err(AiError::Inference(format!(
            "Denoise output tensor too small: got {}, expected {}",
            data_len,
            3 * h * w
        )));
    }
    Ok((w, h))
}

fn tile_starts(dim: usize, tile: usize, stride: usize) -> Vec<usize> {
    if dim <= tile {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut pos = 0usize;
    while pos + tile < dim {
        starts.push(pos);
        pos += stride;
    }
    let last = dim - tile;
    if starts.last().copied() != Some(last) {
        starts.push(last);
    }
    starts
}

/// Builds 1D cosine-feathered tile weights along one axis.
///
/// Edges that touch an adjacent tile fade smoothly from ~0 to 1 across `overlap` pixels,
/// while edges on the image boundary stay at full `1.0` weight.
fn make_tile_axis_weights(
    tile_len: usize,
    overlap: usize,
    fade_start: bool,
    fade_end: bool,
) -> Vec<f32> {
    let mut w = vec![1.0f32; tile_len];
    if overlap == 0 {
        return w;
    }
    let ramp = overlap.min(tile_len);
    if fade_start {
        for (i, slot) in w.iter_mut().enumerate().take(ramp) {
            let t = (i as f32 + 0.5) / ramp as f32;
            *slot *= (0.5 - 0.5 * (PI * t).cos()).max(1e-4);
        }
    }
    if fade_end {
        for i in 0..ramp {
            let t = (i as f32 + 0.5) / ramp as f32;
            let idx = tile_len - 1 - i;
            w[idx] *= (0.5 - 0.5 * (PI * t).cos()).max(1e-4);
        }
    }
    w
}

/// Runs ONNX neural object-removal inpainting (`LaMa-512` / `LaMa-Big FP16`) on a context ROI.
///
/// Supports both 2-input `(image [1, 3, H, W], mask [1, 1, H, W])` graphs and 1-input
/// (`[1, 3, H, W]` or `[1, 4, H, W]`) graphs in FP32 or FP16.
pub(crate) fn infer_inpaint_roi(
    roi_rgb: &[[f32; 3]],
    roi_mask: &[f32],
    roi_w: usize,
    roi_h: usize,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<(Vec<[f32; 3]>, String), AiError> {
    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();
    let (in_w, in_h) = resolve_input_hw(
        &guard.session,
        spec.input_width as usize,
        spec.input_height as usize,
    );
    let (mean, std) = spec.normalization.mean_std();
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];

    let resized_rgb = resize_rgb_f32_bilinear(roi_rgb, roi_w, roi_h, in_w, in_h);
    let resized_mask = resize_mask_maxpool_or_bilinear(roi_mask, roi_w, roi_h, in_w, in_h);
    let hw = in_w * in_h;

    let input_count = guard.session.inputs().len();
    let first_channels = match guard.session.inputs().first().map(|o| o.dtype()) {
        Some(ValueType::Tensor { shape, .. }) if shape.len() == 4 && shape[1] > 0 => {
            shape[1] as usize
        }
        _ => 3,
    };

    let (shape, data) = if input_count >= 2 {
        let mut img_nchw = vec![0.0f32; 3 * hw];
        let mut mask_nchw = vec![0.0f32; hw];
        for i in 0..hw {
            let m = if resized_mask[i] >= 0.25 { 1.0 } else { 0.0 };
            let px = resized_rgb[i];
            img_nchw[i] = (px[0] * (1.0 - m) - mean[0]) * inv_std[0];
            img_nchw[hw + i] = (px[1] * (1.0 - m) - mean[1]) * inv_std[1];
            img_nchw[2 * hw + i] = (px[2] * (1.0 - m) - mean[2]) * inv_std[2];
            mask_nchw[i] = m;
        }
        let img_t = create_input_tensor_at_index(&guard.session, 0, [1, 3, in_h, in_w], img_nchw)?;
        let mask_t =
            create_input_tensor_at_index(&guard.session, 1, [1, 1, in_h, in_w], mask_nchw)?;
        let outputs = guard
            .session
            .run(ort::inputs![img_t, mask_t])
            .map_err(|e| AiError::Inference(format!("{} inpaint run failed: {e}", spec.name)))?;
        if outputs.len() == 0 {
            return Err(AiError::Inference(
                "Inpaint model returned zero outputs".to_owned(),
            ));
        }
        let extracted = extract_tensor_as_f32(&outputs[0])?;
        drop(outputs);
        drop(guard);
        extracted
    } else if first_channels == 4 {
        let mut img_nchw = vec![0.0f32; 4 * hw];
        for i in 0..hw {
            let m = if resized_mask[i] >= 0.25 { 1.0 } else { 0.0 };
            let px = resized_rgb[i];
            img_nchw[i] = (px[0] * (1.0 - m) - mean[0]) * inv_std[0];
            img_nchw[hw + i] = (px[1] * (1.0 - m) - mean[1]) * inv_std[1];
            img_nchw[2 * hw + i] = (px[2] * (1.0 - m) - mean[2]) * inv_std[2];
            img_nchw[3 * hw + i] = m;
        }
        let img_t = create_input_tensor_at_index(&guard.session, 0, [1, 4, in_h, in_w], img_nchw)?;
        let outputs = guard
            .session
            .run(ort::inputs![img_t])
            .map_err(|e| AiError::Inference(format!("{} inpaint run failed: {e}", spec.name)))?;
        if outputs.len() == 0 {
            return Err(AiError::Inference(
                "Inpaint model returned zero outputs".to_owned(),
            ));
        }
        let extracted = extract_tensor_as_f32(&outputs[0])?;
        drop(outputs);
        drop(guard);
        extracted
    } else {
        let mut img_nchw = vec![0.0f32; 3 * hw];
        for i in 0..hw {
            let m = if resized_mask[i] >= 0.25 { 1.0 } else { 0.0 };
            let px = resized_rgb[i];
            img_nchw[i] = (px[0] * (1.0 - m) - mean[0]) * inv_std[0];
            img_nchw[hw + i] = (px[1] * (1.0 - m) - mean[1]) * inv_std[1];
            img_nchw[2 * hw + i] = (px[2] * (1.0 - m) - mean[2]) * inv_std[2];
        }
        let img_t = create_input_tensor_at_index(&guard.session, 0, [1, 3, in_h, in_w], img_nchw)?;
        let outputs = guard
            .session
            .run(ort::inputs![img_t])
            .map_err(|e| AiError::Inference(format!("{} inpaint run failed: {e}", spec.name)))?;
        if outputs.len() == 0 {
            return Err(AiError::Inference(
                "Inpaint model returned zero outputs".to_owned(),
            ));
        }
        let extracted = extract_tensor_as_f32(&outputs[0])?;
        drop(outputs);
        drop(guard);
        extracted
    };

    let (out_w, out_h) = validate_rgb_nchw_output(&shape, data.len())?;
    let out_hw = out_w * out_h;

    // Auto-detect [0, 255] vs [-1, 1] vs [0, 1] output convention.
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in &data[..3 * out_hw] {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let map_val = |v: f32| -> f32 {
        if !v.is_finite() {
            return 0.0;
        }
        if max_v > 2.0 {
            (v / 255.0).clamp(0.0, 1.0)
        } else if min_v < -0.15 {
            (v * 0.5 + 0.5).clamp(0.0, 1.0)
        } else {
            v.clamp(0.0, 1.0)
        }
    };

    let mut out_rgb_model = vec![[0.0f32; 3]; out_hw];
    for i in 0..out_hw {
        out_rgb_model[i] = [
            map_val(data[i]),
            map_val(data[out_hw + i]),
            map_val(data[2 * out_hw + i]),
        ];
    }

    let filled_roi = resize_rgb_f32_bilinear(&out_rgb_model, out_w, out_h, roi_w, roi_h);
    let label = format!("ONNX {} • {provider}", spec.name);
    Ok((filled_roi, label))
}

/// Constructs an arbitrary-rank ONNX Runtime [`DynValue`] matching an input outlet's dtype
/// (`Float16`, `Float32`, `Int64`, or `Int32`).
fn create_typed_tensor(
    dtype: &ValueType,
    shape: Vec<usize>,
    data_f32: Vec<f32>,
) -> Result<DynValue, AiError> {
    match dtype {
        ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        } => {
            let data_f16: Vec<f16> = data_f32.into_par_iter().map(f16::from_f32).collect();
            Tensor::from_array((shape, data_f16))
                .map(Value::into_dyn)
                .map_err(|e| AiError::Inference(format!("FP16 tensor creation failed: {e}")))
        }
        ValueType::Tensor {
            ty: TensorElementType::Int64,
            ..
        } => {
            let data_i64: Vec<i64> = data_f32.into_iter().map(|v| v.round() as i64).collect();
            Tensor::from_array((shape, data_i64))
                .map(Value::into_dyn)
                .map_err(|e| AiError::Inference(format!("Int64 tensor creation failed: {e}")))
        }
        ValueType::Tensor {
            ty: TensorElementType::Int32,
            ..
        } => {
            let data_i32: Vec<i32> = data_f32.into_iter().map(|v| v.round() as i32).collect();
            Tensor::from_array((shape, data_i32))
                .map(Value::into_dyn)
                .map_err(|e| AiError::Inference(format!("Int32 tensor creation failed: {e}")))
        }
        _ => Tensor::from_array((shape, data_f32))
            .map(Value::into_dyn)
            .map_err(|e| AiError::Inference(format!("FP32 tensor creation failed: {e}"))),
    }
}

/// Constructs an arbitrary-rank ONNX Runtime [`SessionInputValue`] from a borrowed `f32`
/// slice matching an input outlet's dtype: zero-copy [`TensorRef`] view for `Float32`, or
/// direct conversion for `Float16` / `Int64` / `Int32` without cloning the source slice.
fn create_typed_tensor_from_slice<'a>(
    dtype: &ValueType,
    shape: Vec<usize>,
    data_f32: &'a [f32],
) -> Result<SessionInputValue<'a>, AiError> {
    match dtype {
        ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        } => {
            let data_f16: Vec<f16> = data_f32.par_iter().map(|&v| f16::from_f32(v)).collect();
            Tensor::from_array((shape, data_f16))
                .map(SessionInputValue::from)
                .map_err(|e| AiError::Inference(format!("FP16 tensor creation failed: {e}")))
        }
        ValueType::Tensor {
            ty: TensorElementType::Int64,
            ..
        } => {
            let data_i64: Vec<i64> = data_f32.iter().map(|&v| v.round() as i64).collect();
            Tensor::from_array((shape, data_i64))
                .map(SessionInputValue::from)
                .map_err(|e| AiError::Inference(format!("Int64 tensor creation failed: {e}")))
        }
        ValueType::Tensor {
            ty: TensorElementType::Int32,
            ..
        } => {
            let data_i32: Vec<i32> = data_f32.iter().map(|&v| v.round() as i32).collect();
            Tensor::from_array((shape, data_i32))
                .map(SessionInputValue::from)
                .map_err(|e| AiError::Inference(format!("Int32 tensor creation failed: {e}")))
        }
        _ => TensorRef::from_array_view((shape, data_f32))
            .map(SessionInputValue::from)
            .map_err(|e| AiError::Inference(format!("FP32 tensor view creation failed: {e}"))),
    }
}

/// Aspect-preserving resize of an sRGB `RGBA16` image so its longest edge equals
/// `max(dst_w, dst_h)` into tightly packed `[new_h, new_w, 3]` HWC `f32` in `[0.0, 255.0]`
/// (for rank-3 MobileSAM encoders that perform normalization and 1024x1024 padding in-graph).
fn resize_rgba16_aspect_hwc_255_f32(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<f32>, usize, usize) {
    let scale = (dst_w as f32 / src_w.max(1) as f32).min(dst_h as f32 / src_h.max(1) as f32);
    let new_w = ((src_w as f32 * scale).round() as usize).clamp(1, dst_w);
    let new_h = ((src_h as f32 * scale).round() as usize).clamp(1, dst_h);

    let mut out = vec![0.0f32; new_h * new_w * 3];
    let u16_to_255 = 255.0 / 65535.0;
    let scale_x = src_w as f32 / new_w as f32;
    let scale_y = src_h as f32 / new_h as f32;
    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;

    out.par_chunks_exact_mut(new_w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            let src_row0 = y0 * src_w;
            let src_row1 = y1 * src_w;

            for x in 0..new_w {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;

                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;

                let i00 = (src_row0 + x0) * 4;
                let i10 = (src_row0 + x1) * 4;
                let i01 = (src_row1 + x0) * 4;
                let i11 = (src_row1 + x1) * 4;

                let dst = x * 3;
                row[dst] = (rgba16_srgb[i00] as f32 * w00
                    + rgba16_srgb[i10] as f32 * w10
                    + rgba16_srgb[i01] as f32 * w01
                    + rgba16_srgb[i11] as f32 * w11)
                    * u16_to_255;
                row[dst + 1] = (rgba16_srgb[i00 + 1] as f32 * w00
                    + rgba16_srgb[i10 + 1] as f32 * w10
                    + rgba16_srgb[i01 + 1] as f32 * w01
                    + rgba16_srgb[i11 + 1] as f32 * w11)
                    * u16_to_255;
                row[dst + 2] = (rgba16_srgb[i00 + 2] as f32 * w00
                    + rgba16_srgb[i10 + 2] as f32 * w10
                    + rgba16_srgb[i01 + 2] as f32 * w01
                    + rgba16_srgb[i11 + 2] as f32 * w11)
                    * u16_to_255;
            }
        });

    (out, new_w, new_h)
}

/// Aspect-preserving resize of an sRGB `RGBA16` image so its longest edge equals `max(dst_w, dst_h)`,
/// ImageNet-normalized and zero-padded at the bottom/right into `[1, 3, dst_h, dst_w]` NCHW `f32`.
/// Returns `(nchw_data, new_w, new_h)`.
fn resize_rgba16_aspect_pad_nchw_f32(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> (Vec<f32>, usize, usize) {
    let scale = (dst_w as f32 / src_w.max(1) as f32).min(dst_h as f32 / src_h.max(1) as f32);
    let new_w = ((src_w as f32 * scale).round() as usize).clamp(1, dst_w);
    let new_h = ((src_h as f32 * scale).round() as usize).clamp(1, dst_h);

    let hw = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * hw];
    let inv_u16 = 1.0 / 65535.0;
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];
    let scale_x = src_w as f32 / new_w as f32;
    let scale_y = src_h as f32 / new_h as f32;
    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;

    let (ch0, rest) = out.split_at_mut(hw);
    let (ch1, ch2) = rest.split_at_mut(hw);

    ch0.par_chunks_exact_mut(dst_w)
        .zip(ch1.par_chunks_exact_mut(dst_w))
        .zip(ch2.par_chunks_exact_mut(dst_w))
        .take(new_h)
        .enumerate()
        .for_each(|(y, ((row_r, row_g), row_b))| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            let src_row0 = y0 * src_w;
            let src_row1 = y1 * src_w;

            for x in 0..new_w {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;

                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;

                let i00 = (src_row0 + x0) * 4;
                let i10 = (src_row0 + x1) * 4;
                let i01 = (src_row1 + x0) * 4;
                let i11 = (src_row1 + x1) * 4;

                let r = (rgba16_srgb[i00] as f32 * w00
                    + rgba16_srgb[i10] as f32 * w10
                    + rgba16_srgb[i01] as f32 * w01
                    + rgba16_srgb[i11] as f32 * w11)
                    * inv_u16;
                let g = (rgba16_srgb[i00 + 1] as f32 * w00
                    + rgba16_srgb[i10 + 1] as f32 * w10
                    + rgba16_srgb[i01 + 1] as f32 * w01
                    + rgba16_srgb[i11 + 1] as f32 * w11)
                    * inv_u16;
                let b = (rgba16_srgb[i00 + 2] as f32 * w00
                    + rgba16_srgb[i10 + 2] as f32 * w10
                    + rgba16_srgb[i01 + 2] as f32 * w01
                    + rgba16_srgb[i11 + 2] as f32 * w11)
                    * inv_u16;

                row_r[x] = (r - mean[0]) * inv_std[0];
                row_g[x] = (g - mean[1]) * inv_std[1];
                row_b[x] = (b - mean[2]) * inv_std[2];
            }
        });

    (out, new_w, new_h)
}

/// Bilinearly samples a normalized UV sub-rectangle `crop_uv = [u0, v0, u1, v1]` from an
/// sRGB `RGBA16` image directly into `[1, 3, dst_h, dst_w]` normalized NCHW `f32`.
#[allow(clippy::too_many_arguments)]
fn resize_rgba16_crop_to_nchw_f32(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    crop_uv: [f32; 4],
    dst_w: usize,
    dst_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let hw = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * hw];
    let inv_u16 = 1.0 / 65535.0;
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];

    let u0 = crop_uv[0].clamp(0.0, 1.0);
    let v0 = crop_uv[1].clamp(0.0, 1.0);
    let u1 = crop_uv[2].clamp(0.0, 1.0);
    let v1 = crop_uv[3].clamp(0.0, 1.0);

    let x_start = u0 * src_w as f32;
    let y_start = v0 * src_h as f32;
    let crop_w = (u1 - u0).max(1e-5) * src_w as f32;
    let crop_h = (v1 - v0).max(1e-5) * src_h as f32;

    let scale_x = crop_w / dst_w.max(1) as f32;
    let scale_y = crop_h / dst_h.max(1) as f32;
    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;

    let (ch0, rest) = out.split_at_mut(hw);
    let (ch1, ch2) = rest.split_at_mut(hw);

    ch0.par_chunks_exact_mut(dst_w)
        .zip(ch1.par_chunks_exact_mut(dst_w))
        .zip(ch2.par_chunks_exact_mut(dst_w))
        .enumerate()
        .for_each(|(y, ((row_r, row_g), row_b))| {
            let fy = (y_start + (y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            let src_row0 = y0 * src_w;
            let src_row1 = y1 * src_w;

            for x in 0..dst_w {
                let fx = (x_start + (x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;

                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;

                let i00 = (src_row0 + x0) * 4;
                let i10 = (src_row0 + x1) * 4;
                let i01 = (src_row1 + x0) * 4;
                let i11 = (src_row1 + x1) * 4;

                let r = (rgba16_srgb[i00] as f32 * w00
                    + rgba16_srgb[i10] as f32 * w10
                    + rgba16_srgb[i01] as f32 * w01
                    + rgba16_srgb[i11] as f32 * w11)
                    * inv_u16;
                let g = (rgba16_srgb[i00 + 1] as f32 * w00
                    + rgba16_srgb[i10 + 1] as f32 * w10
                    + rgba16_srgb[i01 + 1] as f32 * w01
                    + rgba16_srgb[i11 + 1] as f32 * w11)
                    * inv_u16;
                let b = (rgba16_srgb[i00 + 2] as f32 * w00
                    + rgba16_srgb[i10 + 2] as f32 * w10
                    + rgba16_srgb[i01 + 2] as f32 * w01
                    + rgba16_srgb[i11 + 2] as f32 * w11)
                    * inv_u16;

                row_r[x] = (r - mean[0]) * inv_std[0];
                row_g[x] = (g - mean[1]) * inv_std[1];
                row_b[x] = (b - mean[2]) * inv_std[2];
            }
        });

    out
}

/// Bilinearly samples a single-channel `f32` map at normalized coordinates `(u, v) in [0, 1]`.
#[inline]
fn sample_f32_map_bilinear(map: &[f32], w: usize, h: usize, u: f32, v: f32) -> f32 {
    if w == 0 || h == 0 || map.is_empty() {
        return 0.0;
    }
    let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let wx0 = 1.0 - wx;
    let wy0 = 1.0 - wy;
    let r0 = y0 * w;
    let r1 = y1 * w;
    (map[r0 + x0] * (wx0 * wy0)
        + map[r0 + x1] * (wx * wy0)
        + map[r1 + x0] * (wx0 * wy)
        + map[r1 + x1] * (wx * wy))
        .clamp(0.0, 1.0)
}

/// Computes a fast 64-bit FNV-1a content fingerprint over ~4096 strided RGBA16 pixel samples
/// (taking `< 0.1 ms`) so the MobileSAM ViT image-embedding cache safely distinguishes images
/// without hashing the entire full-resolution pixel buffer.
pub(crate) fn compute_sam_image_fingerprint(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    fn mix_u64(mut hash: u64, val: u64) -> u64 {
        for b in val.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }

    let mut hash = FNV_OFFSET;
    hash = mix_u64(hash, u64::from(src_width));
    hash = mix_u64(hash, u64::from(src_height));
    hash = mix_u64(hash, rgba16_srgb.len() as u64);

    let avail_pixels = rgba16_srgb.len() / 4;
    let total_pixels = (src_width as usize)
        .saturating_mul(src_height as usize)
        .min(avail_pixels);
    if total_pixels == 0 {
        return hash;
    }

    let sample_count = total_pixels.min(4096);
    for k in 0..sample_count {
        let px = if sample_count == total_pixels {
            k
        } else {
            (k * (total_pixels - 1)) / (sample_count - 1).max(1)
        };
        let base = px * 4;
        let packed = u64::from(rgba16_srgb[base])
            | (u64::from(rgba16_srgb[base + 1]) << 16)
            | (u64::from(rgba16_srgb[base + 2]) << 32)
            | (u64::from(rgba16_srgb[base + 3]) << 48);
        hash = mix_u64(hash, packed);
    }

    hash
}

/// Encodes optional UV bounding box and positive/negative click points into official SAM ONNX
/// `point_coords` (`[1, N, 2]` flattened) and `point_labels` (`[1, N]`) vectors in resized
/// encoder coordinates `(new_w, new_h)`.
///
/// Official SAM ONNX label mapping:
/// - Positive foreground point: `1.0`
/// - Negative background point: `0.0`
/// - Box top-left corner: `2.0`, bottom-right corner: `3.0`
/// - Points-only padding rule: when `box_uv.is_none()`, appends one dummy `(0.0, 0.0)` point
///   with label `-1.0` (omitted whenever `box_uv.is_some()`).
pub(crate) fn encode_sam_prompt_tensors(
    box_uv: Option<[f32; 4]>,
    points: &[ObjectPromptPoint],
    new_w: usize,
    new_h: usize,
) -> (Vec<f32>, Vec<f32>) {
    let wf = new_w as f32;
    let hf = new_h as f32;
    let extra = if box_uv.is_some() { 2 } else { 1 };
    let cap = points.len() + extra;
    let mut coords = Vec::with_capacity(cap * 2);
    let mut labels = Vec::with_capacity(cap);

    for pt in points {
        let u = pt.uv[0].clamp(0.0, 1.0);
        let v = pt.uv[1].clamp(0.0, 1.0);
        coords.push((u * wf).clamp(0.0, wf));
        coords.push((v * hf).clamp(0.0, hf));
        labels.push(if pt.positive { 1.0 } else { 0.0 });
    }

    if let Some(b) = box_uv {
        let u0 = b[0].min(b[2]).clamp(0.0, 1.0);
        let v0 = b[1].min(b[3]).clamp(0.0, 1.0);
        let u1 = b[0].max(b[2]).clamp(0.0, 1.0);
        let v1 = b[1].max(b[3]).clamp(0.0, 1.0);
        coords.push((u0 * wf).clamp(0.0, wf));
        coords.push((v0 * hf).clamp(0.0, hf));
        labels.push(2.0);
        coords.push((u1 * wf).clamp(0.0, wf));
        coords.push((v1 * hf).clamp(0.0, hf));
        labels.push(3.0);
    } else {
        // SAM ONNX decoder requires a trailing (-1.0) padding token for points-only prompts.
        coords.push(0.0);
        coords.push(0.0);
        labels.push(-1.0);
    }

    (coords, labels)
}

fn derive_fallback_crop_box(
    box_uv: Option<[f32; 4]>,
    points: &[ObjectPromptPoint],
) -> Option<[f32; 4]> {
    if let Some(b) = box_uv {
        return Some([
            b[0].min(b[2]).clamp(0.0, 1.0),
            b[1].min(b[3]).clamp(0.0, 1.0),
            b[0].max(b[2]).clamp(0.0, 1.0),
            b[1].max(b[3]).clamp(0.0, 1.0),
        ]);
    }
    let pos_pts: Vec<[f32; 2]> = points
        .iter()
        .filter(|p| p.positive)
        .map(|p| [p.uv[0].clamp(0.0, 1.0), p.uv[1].clamp(0.0, 1.0)])
        .collect();
    if pos_pts.is_empty() {
        return None;
    }
    let mut min_u = 1.0f32;
    let mut min_v = 1.0f32;
    let mut max_u = 0.0f32;
    let mut max_v = 0.0f32;
    for [u, v] in pos_pts {
        min_u = min_u.min(u);
        min_v = min_v.min(v);
        max_u = max_u.max(u);
        max_v = max_v.max(v);
    }
    let pad_u = ((max_u - min_u) * 0.35).clamp(0.14, 0.28);
    let pad_v = ((max_v - min_v) * 0.35).clamp(0.14, 0.28);
    Some([
        (min_u - pad_u).clamp(0.0, 1.0),
        (min_v - pad_v).clamp(0.0, 1.0),
        (max_u + pad_u).clamp(0.0, 1.0),
        (max_v + pad_v).clamp(0.0, 1.0),
    ])
}

/// Runs true 2-stage promptable `MobileSAM` (`mobile_sam_image_encoder.onnx` +
/// `sam_mask_decoder_single.onnx`) conditioned on an optional UV bounding box and/or
/// positive/negative click points, caching ViT image embeddings per image (LRU capacity 2)
/// so interactive `+`/`-` refinements execute only the lightweight SAM mask decoder.
///
/// If the installed `ObjectSelect` file lacks `sam_mask_decoder_single.onnx`, falls back to
/// [`infer_subject_on_box_crop`] when no negative points conflict (otherwise returns an error
/// so the caller can invoke the offline prompt solver).
#[allow(clippy::too_many_arguments)]
pub(crate) fn infer_object_prompt_mask(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    box_uv: Option<[f32; 4]>,
    points: &[ObjectPromptPoint],
    mask_dim: u32,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<GeneratedMask, AiError> {
    if box_uv.is_none() && points.is_empty() {
        return Err(AiError::Inference(
            "MobileSAM prompt requires at least a bounding box or one point".to_owned(),
        ));
    }

    let has_negative_points = points.iter().any(|p| !p.positive);
    let decoder_path = model_path
        .parent()
        .map(|d| d.join("sam_mask_decoder_single.onnx"))
        .filter(|p| p.is_file());

    let Some(dec_path) = decoder_path else {
        if !has_negative_points && let Some(fallback_box) = derive_fallback_crop_box(box_uv, points)
        {
            return infer_subject_on_box_crop(
                rgba16_srgb,
                src_width,
                src_height,
                fallback_box,
                mask_dim,
                spec,
                model_path,
            );
        }
        return Err(AiError::InvalidModel(
            "sam_mask_decoder_single.onnx is missing for point-prompted MobileSAM".to_owned(),
        ));
    };

    let start = Instant::now();
    let sw = src_width as usize;
    let sh = src_height as usize;
    let (mask_w, mask_h) = compute_target_dims(src_width, src_height, mask_dim);
    let (mean, std) = spec.normalization.mean_std();
    let fingerprint = compute_sam_image_fingerprint(rgba16_srgb, src_width, src_height);

    // Stage 1: Lookup cached MobileSAM ViT image embedding (LRU, capacity 2), or run encoder.
    let cached_hit = {
        let mut cache = sam_embedding_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(pos) = cache.iter().position(|e| {
            e.model_path == model_path
                && e.src_width == src_width
                && e.src_height == src_height
                && e.content_fingerprint == fingerprint
        }) {
            let entry = cache.remove(pos);
            let cloned = (
                entry.emb_shape.clone(),
                Arc::clone(&entry.emb_data),
                entry.in_w,
                entry.in_h,
                entry.new_w,
                entry.new_h,
                entry.provider_label.clone(),
            );
            cache.push(entry);
            Some(cloned)
        } else {
            None
        }
    };

    let (emb_shape, emb_data, in_w, in_h, new_w, new_h, enc_provider, cache_hit) =
        if let Some((emb_shape, emb_data, in_w, in_h, new_w, new_h, provider)) = cached_hit {
            (
                emb_shape, emb_data, in_w, in_h, new_w, new_h, provider, true,
            )
        } else {
            let (emb_shape, emb_data, in_w, in_h, new_w, new_h, enc_provider) = {
                let cached = get_or_load_session(model_path)?;
                let mut guard = cached
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let provider = guard.provider.label().to_owned();
                let first_input_dtype = guard.session.inputs().first().map(|o| o.dtype().clone());
                let (input_tensor, in_w, in_h, new_w, new_h) = if let Some(dtype) =
                    first_input_dtype.as_ref().filter(
                        |dt| matches!(dt, ValueType::Tensor { shape, .. } if shape.len() == 3),
                    ) {
                    // Rank-3 HWC MobileSAM encoder (e.g. Acly/MobileSAM `input_image: [H, W, 3]` in
                    // 0..255 sRGB): normalization, HWC->CHW transpose, and 1024x1024 padding happen in-graph.
                    let target_w = spec.input_width as usize;
                    let target_h = spec.input_height as usize;
                    let (hwc_data, new_w, new_h) =
                        resize_rgba16_aspect_hwc_255_f32(rgba16_srgb, sw, sh, target_w, target_h);
                    let tensor = create_typed_tensor(dtype, vec![new_h, new_w, 3], hwc_data)?;
                    (tensor, target_w, target_h, new_w, new_h)
                } else {
                    let (in_w, in_h) = resolve_input_hw(
                        &guard.session,
                        spec.input_width as usize,
                        spec.input_height as usize,
                    );
                    let (input_data, new_w, new_h) = resize_rgba16_aspect_pad_nchw_f32(
                        rgba16_srgb,
                        sw,
                        sh,
                        in_w,
                        in_h,
                        mean,
                        std,
                    );
                    let tensor = create_input_tensor_for_session(
                        &guard.session,
                        [1, 3, in_h, in_w],
                        input_data,
                    )?;
                    (tensor, in_w, in_h, new_w, new_h)
                };
                let outputs = guard.session.run(ort::inputs![input_tensor]).map_err(|e| {
                    AiError::Inference(format!("{} encoder run failed: {e}", spec.name))
                })?;
                if outputs.len() == 0 {
                    return Err(AiError::Inference(
                        "MobileSAM encoder returned zero outputs".to_owned(),
                    ));
                }
                let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
                (shape, data, in_w, in_h, new_w, new_h, provider)
            };

            // If the model isn't a 256-channel SAM ViT encoder, fall back to single-channel box crop.
            if emb_shape.len() != 4 || emb_shape[1] != 256 || emb_shape[2] <= 0 || emb_shape[3] <= 0
            {
                if !has_negative_points
                    && let Some(fallback_box) = derive_fallback_crop_box(box_uv, points)
                {
                    return infer_subject_on_box_crop(
                        rgba16_srgb,
                        src_width,
                        src_height,
                        fallback_box,
                        mask_dim,
                        spec,
                        model_path,
                    );
                }
                return Err(AiError::InvalidModel(format!(
                    "{} did not output 256-channel SAM image embeddings",
                    spec.name
                )));
            }

            let emb_data = Arc::new(emb_data);

            {
                let mut cache = sam_embedding_cache()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                cache.retain(|e| {
                    !(e.model_path == model_path
                        && e.src_width == src_width
                        && e.src_height == src_height
                        && e.content_fingerprint == fingerprint)
                });
                if cache.len() >= SAM_EMBEDDING_CACHE_CAPACITY {
                    cache.remove(0);
                }
                cache.push(CachedSamEmbedding {
                    model_path: model_path.to_path_buf(),
                    src_width,
                    src_height,
                    content_fingerprint: fingerprint,
                    emb_shape: emb_shape.clone(),
                    emb_data: Arc::clone(&emb_data),
                    in_w,
                    in_h,
                    new_w,
                    new_h,
                    provider_label: enc_provider.clone(),
                });
            }

            (
                emb_shape,
                emb_data,
                in_w,
                in_h,
                new_w,
                new_h,
                enc_provider,
                false,
            )
        };

    let emb_c = emb_shape[1] as usize;
    let emb_h = emb_shape[2] as usize;
    let emb_w = emb_shape[3] as usize;

    // Stage 2: SAM Mask Decoder with combined box + positive/negative point prompts.
    let (point_coords, point_labels) = encode_sam_prompt_tensors(box_uv, points, new_w, new_h);
    let num_prompt_pts = point_labels.len();

    let (mask_shape, mask_data, iou_scores) = {
        let dec_cached = get_or_load_session(&dec_path)?;
        let mut dec_guard = dec_cached
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let input_specs: Vec<(String, ValueType)> = dec_guard
            .session
            .inputs()
            .iter()
            .map(|o| (o.name().to_owned(), o.dtype().clone()))
            .collect();
        let output_names: Vec<String> = dec_guard
            .session
            .outputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect();

        let mut dec_inputs: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(input_specs.len());
        for (name, dtype) in &input_specs {
            let lower = name.to_ascii_lowercase();
            let tensor: SessionInputValue<'_> = if lower == "image_embeddings"
                || lower.contains("embed")
            {
                create_typed_tensor_from_slice(
                    dtype,
                    vec![1, emb_c, emb_h, emb_w],
                    emb_data.as_slice(),
                )?
            } else if lower == "point_coords" || lower.contains("coord") {
                create_typed_tensor_from_slice(
                    dtype,
                    vec![1, num_prompt_pts, 2],
                    point_coords.as_slice(),
                )?
            } else if lower == "point_labels" || lower.contains("label") {
                create_typed_tensor_from_slice(
                    dtype,
                    vec![1, num_prompt_pts],
                    point_labels.as_slice(),
                )?
            } else if lower == "has_mask_input" || lower.contains("has_mask") {
                create_typed_tensor(dtype, vec![1], vec![0.0])?.into()
            } else if lower == "mask_input" || lower.contains("mask_in") {
                create_typed_tensor(dtype, vec![1, 1, 256, 256], vec![0.0; 256 * 256])?.into()
            } else if lower == "orig_im_size" || lower.contains("orig_im") || lower.contains("size")
            {
                create_typed_tensor(dtype, vec![2], vec![new_h as f32, new_w as f32])?.into()
            } else {
                return Err(AiError::Inference(format!(
                    "Unsupported MobileSAM decoder input '{name}'"
                )));
            };
            dec_inputs.push((name.clone(), tensor));
        }

        let dec_outputs = dec_guard.session.run(dec_inputs).map_err(|e| {
            AiError::Inference(format!("{} mask decoder run failed: {e}", spec.name))
        })?;
        if dec_outputs.len() == 0 {
            return Err(AiError::Inference(
                "MobileSAM mask decoder returned zero outputs".to_owned(),
            ));
        }

        let mut best_mask: Option<(bool, Vec<i64>, Vec<f32>)> = None;
        let mut iou_vec: Option<Vec<f32>> = None;

        for idx in 0..dec_outputs.len() {
            let out_name = output_names
                .get(idx)
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            let Ok((sh_vec, vals)) = extract_tensor_as_f32(&dec_outputs[idx]) else {
                continue;
            };
            if sh_vec.len() == 4 && sh_vec[1] > 0 && sh_vec[2] > 0 && sh_vec[3] > 0 {
                let is_primary =
                    out_name == "masks" || (out_name.contains("mask") && !out_name.contains("low"));
                let replace = match &best_mask {
                    None => true,
                    Some((prev_primary, prev_sh, _)) => {
                        (is_primary && !prev_primary)
                            || (is_primary == *prev_primary
                                && sh_vec[2] * sh_vec[3] > prev_sh[2] * prev_sh[3])
                    }
                };
                if replace {
                    best_mask = Some((is_primary, sh_vec, vals));
                }
            } else if out_name.contains("iou") || (iou_vec.is_none() && sh_vec.len() <= 2) {
                iou_vec = Some(vals);
            }
        }

        let Some((_, m_shape, m_data)) = best_mask else {
            return Err(AiError::Inference(
                "MobileSAM decoder did not return a rank-4 mask tensor".to_owned(),
            ));
        };
        (m_shape, m_data, iou_vec)
    };

    let num_masks = mask_shape[1] as usize;
    let out_h = mask_shape[2] as usize;
    let out_w = mask_shape[3] as usize;
    let out_hw = out_w * out_h;
    if mask_data.len() < num_masks * out_hw {
        return Err(AiError::Inference(format!(
            "MobileSAM mask tensor too small: got {}, expected {}",
            mask_data.len(),
            num_masks * out_hw
        )));
    }

    // Pick highest-IoU mask channel (or channel 0 if single-mask decoder).
    let best_ch = if let Some(ious) = iou_scores
        && num_masks > 1
    {
        (0..num_masks.min(ious.len()))
            .filter(|&i| ious[i].is_finite())
            .max_by(|&a, &b| ious[a].total_cmp(&ious[b]))
            .unwrap_or(0)
    } else {
        0
    };

    let ch_slice = &mask_data[best_ch * out_hw..(best_ch + 1) * out_hw];
    let prob_full: Vec<f32> = ch_slice
        .par_iter()
        .map(|&v| {
            if v.is_finite() {
                1.0 / (1.0 + (-v.clamp(-40.0, 40.0)).exp())
            } else {
                0.0
            }
        })
        .collect();

    // If decoder returned a square padded mask (e.g. [1, N, 256, 256]) for a non-square image,
    // crop to the proportional active (new_w/in_w, new_h/in_h) top-left region; if it already
    // unpadded to (new_w, new_h) or (sw, sh), use the full output directly.
    let already_unpadded =
        (out_w.abs_diff(new_w) <= 2 && out_h.abs_diff(new_h) <= 2) || (out_w == sw && out_h == sh);
    let (active_w, active_h, active_prob) =
        if !already_unpadded && out_w == out_h && (new_w != in_w || new_h != in_h) {
            let aw = ((out_w as f32 * new_w as f32 / in_w.max(1) as f32).round() as usize)
                .clamp(1, out_w);
            let ah = ((out_h as f32 * new_h as f32 / in_h.max(1) as f32).round() as usize)
                .clamp(1, out_h);
            let mut cropped = vec![0.0f32; aw * ah];
            for y in 0..ah {
                cropped[y * aw..(y + 1) * aw]
                    .copy_from_slice(&prob_full[y * out_w..y * out_w + aw]);
            }
            (aw, ah, cropped)
        } else {
            (out_w, out_h, prob_full)
        };

    let resized = resize_f32_map_bilinear(&active_prob, active_w, active_h, mask_w, mask_h);
    let rgb_guide = extract_rgb_preview(rgba16_srgb, sw, sh, mask_w, mask_h);
    let radius = (mask_w.min(mask_h) / 64).clamp(4, 12);
    let refined = guided_filter_rgb(&rgb_guide, &resized, mask_w, mask_h, radius, 0.0015);

    let model_label = if spec.name.starts_with("MobileSAM") {
        "MobileSAM"
    } else {
        spec.name.as_str()
    };
    let pt_count = points.len();
    let mode_label = match (cache_hit, box_uv.is_some(), pt_count) {
        (true, true, 0) => "Cached Encoder + Box".to_owned(),
        (true, false, 0) => "Cached Encoder".to_owned(),
        (true, _, n) => format!("Cached Encoder + {n} pts"),
        (false, true, 0) => "Box Prompt".to_owned(),
        (false, true, n) => format!("Box + {n} pts"),
        (false, false, n) => format!("{n} pts"),
    };

    Ok(GeneratedMask {
        target: AiMaskTarget::Subject,
        width: mask_w as u32,
        height: mask_h as u32,
        alpha_r8: quantize_u8(&refined),
        engine_label: format!("ONNX {model_label} ({mode_label}) • {enc_provider}"),
        elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
    })
}

/// Runs true 2-stage box-prompted `MobileSAM` (`mobile_sam_image_encoder.onnx` +
/// `sam_mask_decoder_single.onnx`) conditioned on `box_uv`.
///
/// If the installed `ObjectSelect` file is instead a single-stage binary segmentation model
/// without a SAM decoder companion, falls back cleanly to [`infer_subject_on_box_crop`].
#[allow(dead_code)]
pub(crate) fn infer_object_box_mask(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    box_uv: [f32; 4],
    mask_dim: u32,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<GeneratedMask, AiError> {
    infer_object_prompt_mask(
        rgba16_srgb,
        src_width,
        src_height,
        Some(box_uv),
        &[],
        mask_dim,
        spec,
        model_path,
    )
}

/// Runs a single-channel foreground segmentation model (`BiRefNet-Lite`, `BEN2`, `RMBG-1.4`,
/// or a custom single-stage model) on a padded crop around `box_uv`, projecting the matte
/// back into the full frame and refining edges with 3-channel RGB color-guided filtering.
pub(crate) fn infer_subject_on_box_crop(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    box_uv: [f32; 4],
    mask_dim: u32,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<GeneratedMask, AiError> {
    let start = Instant::now();
    let (mask_w, mask_h) = compute_target_dims(src_width, src_height, mask_dim);
    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();
    let (in_w, in_h) = resolve_input_hw(
        &guard.session,
        spec.input_width as usize,
        spec.input_height as usize,
    );
    let (mean, std) = spec.normalization.mean_std();

    // Crop a padded window around `box_uv` so subject segmentation isolates the target object.
    let sw = src_width as usize;
    let sh = src_height as usize;
    let bx0 = ((box_uv[0] * sw as f32).floor() as usize).min(sw.saturating_sub(1));
    let by0 = ((box_uv[1] * sh as f32).floor() as usize).min(sh.saturating_sub(1));
    let bx1 = ((box_uv[2] * sw as f32).ceil() as usize).clamp(bx0 + 1, sw);
    let by1 = ((box_uv[3] * sh as f32).ceil() as usize).clamp(by0 + 1, sh);
    let pad_x = ((bx1 - bx0) / 4).max(8);
    let pad_y = ((by1 - by0) / 4).max(8);
    let cx0 = bx0.saturating_sub(pad_x);
    let cy0 = by0.saturating_sub(pad_y);
    let cx1 = (bx1 + pad_x).min(sw);
    let cy1 = (by1 + pad_y).min(sh);
    let cw = (cx1 - cx0).max(1);
    let ch = (cy1 - cy0).max(1);

    let crop_uv = [
        cx0 as f32 / sw as f32,
        cy0 as f32 / sh as f32,
        cx1 as f32 / sw as f32,
        cy1 as f32 / sh as f32,
    ];
    let input_data =
        resize_rgba16_crop_to_nchw_f32(rgba16_srgb, sw, sh, crop_uv, in_w, in_h, mean, std);
    let input_tensor =
        create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], input_data)?;
    let outputs = guard
        .session
        .run(ort::inputs![input_tensor])
        .map_err(|e| AiError::Inference(format!("{} box-crop run failed: {e}", spec.name)))?;
    if outputs.len() == 0 {
        return Err(AiError::Inference(
            "Object select model returned zero outputs".to_owned(),
        ));
    }

    let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
    drop(outputs);
    drop(guard);
    if shape.len() == 4 && shape[1] > 4 {
        return Err(AiError::InvalidModel(format!(
            "{} produced {}-channel embeddings instead of a single-channel mask (missing decoder)",
            spec.name, shape[1]
        )));
    }
    let (out_w, out_h, raw_map) = extract_single_channel_map(&shape, &data)?;
    let norm_crop = normalize_probability_map(raw_map);

    // Project crop mask back into full `(mask_w, mask_h)` frame with bilinear sampling inside `box_uv`.
    let mut full_mask = vec![0.0f32; mask_w * mask_h];
    let mx0 = ((box_uv[0] * mask_w as f32).floor() as usize).min(mask_w.saturating_sub(1));
    let my0 = ((box_uv[1] * mask_h as f32).floor() as usize).min(mask_h.saturating_sub(1));
    let mx1 = ((box_uv[2] * mask_w as f32).ceil() as usize).clamp(mx0 + 1, mask_w);
    let my1 = ((box_uv[3] * mask_h as f32).ceil() as usize).clamp(my0 + 1, mask_h);

    let u_crop0 = cx0 as f32 / sw as f32;
    let v_crop0 = cy0 as f32 / sh as f32;
    let u_crop_span = (cw as f32 / sw as f32).max(1e-5);
    let v_crop_span = (ch as f32 / sh as f32).max(1e-5);

    for y in my0..my1 {
        let v = (y as f32 + 0.5) / mask_h as f32;
        let cv = ((v - v_crop0) / v_crop_span).clamp(0.0, 1.0);
        for x in mx0..mx1 {
            let u = (x as f32 + 0.5) / mask_w as f32;
            let cu = ((u - u_crop0) / u_crop_span).clamp(0.0, 1.0);
            full_mask[y * mask_w + x] = sample_f32_map_bilinear(&norm_crop, out_w, out_h, cu, cv);
        }
    }

    let rgb_guide = extract_rgb_preview(rgba16_srgb, sw, sh, mask_w, mask_h);
    let radius = (mask_w.min(mask_h) / 64).clamp(4, 12);
    let refined = guided_filter_rgb(&rgb_guide, &full_mask, mask_w, mask_h, radius, 0.0015);

    Ok(GeneratedMask {
        target: AiMaskTarget::Subject,
        width: mask_w as u32,
        height: mask_h as u32,
        alpha_r8: quantize_u8(&refined),
        engine_label: format!("ONNX {} (Box Crop) • {provider}", spec.name),
        elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
    })
}

/// Runs ONNX multi-part human/portrait parsing (`SegFormer-B5 Face Parsing` / `SegFormer-B2 Human/Clothes`)
/// ONCE per detected face crop (or once full-frame) and extracts upscaled `(mask_w × mask_h)`
/// probability maps for ALL requested `parts`.
///
/// When `person_box_uv` is `Some(box_uv)`, scopes face-parsing to ONLY that detected person
/// and applies a smooth spatial person corridor to full-frame human/clothes outputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn infer_people_parts_batch_prob_maps(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    parts: &[PeopleMaskPart],
    person_box_uv: Option<[f32; 4]>,
    mask_w: usize,
    mask_h: usize,
    spec: &ModelSpec,
    model_path: &Path,
    models: &ModelManager,
) -> Result<HashMap<PeopleMaskPart, (Vec<f32>, String)>, AiError> {
    if parts.is_empty() {
        return Ok(HashMap::new());
    }
    let sw = src_width as usize;
    let sh = src_height as usize;

    // Detect whether this model is a 19-class face-parsing model before locking the session
    // so YuNet face detection can run once without any session lock contention.
    let wants_face_crop = parts
        .iter()
        .any(|p| !matches!(p, PeopleMaskPart::Clothes | PeopleMaskPart::EntirePerson));
    let is_face_parsing_candidate = spec.kind == AiModelKind::PeopleSegment
        && !spec.filename.contains("clothes")
        && !spec.filename.contains("human")
        && wants_face_crop;

    let face_crops: Vec<[f32; 4]> = if is_face_parsing_candidate {
        if let Some(box_uv) = person_box_uv {
            vec![compute_face_head_crop_uv(box_uv)]
        } else {
            let (pw, ph) = compute_target_dims(src_width, src_height, 640);
            let rgb_f32 = extract_rgb_preview(rgba16_srgb, sw, sh, pw, ph);
            let mut rgb8 = Vec::with_capacity(pw * ph * 3);
            for px in rgb_f32 {
                rgb8.push((px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
                rgb8.push((px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
                rgb8.push((px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            let (mut detected, _) = detect_faces_with_models(&rgb8, pw as u32, ph as u32, models);
            detected.sort_by(|a, b| {
                let area_a =
                    (a.box_uv[2] - a.box_uv[0]).max(0.0) * (a.box_uv[3] - a.box_uv[1]).max(0.0);
                let area_b =
                    (b.box_uv[2] - b.box_uv[0]).max(0.0) * (b.box_uv[3] - b.box_uv[1]).max(0.0);
                area_b.total_cmp(&area_a)
            });
            detected.truncate(8);
            detected
                .into_iter()
                .map(|f| compute_face_head_crop_uv(f.box_uv))
                .collect()
        }
    } else {
        Vec::new()
    };

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();
    let (in_w, in_h) = resolve_input_hw(
        &guard.session,
        spec.input_width as usize,
        spec.input_height as usize,
    );
    let (mean, std) = spec.normalization.mean_std();

    let static_out_classes = guard
        .session
        .outputs()
        .first()
        .and_then(|o| match o.dtype() {
            ValueType::Tensor { shape, .. } if shape.len() == 4 && shape[1] > 0 => {
                Some(shape[1] as usize)
            }
            _ => None,
        });
    let use_face_crops = !face_crops.is_empty() && static_out_classes != Some(18);

    if use_face_crops {
        let mut canvases: HashMap<PeopleMaskPart, Vec<f32>> = parts
            .iter()
            .copied()
            .map(|p| (p, vec![0.0f32; mask_w * mask_h]))
            .collect();

        for crop_uv in &face_crops {
            let input_data = resize_rgba16_crop_to_nchw_f32(
                rgba16_srgb,
                sw,
                sh,
                *crop_uv,
                in_w,
                in_h,
                mean,
                std,
            );
            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], input_data)?;
            let outputs = guard.session.run(ort::inputs![input_tensor]).map_err(|e| {
                AiError::Inference(format!("{} face-crop parse run failed: {e}", spec.name))
            })?;
            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "People parsing model returned zero outputs".to_owned(),
                ));
            }
            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;

            let [cu0, cv0, cu1, cv1] = *crop_uv;
            let cu_span = (cu1 - cu0).max(1e-5);
            let cv_span = (cv1 - cv0).max(1e-5);
            let mx0 = ((cu0 * mask_w as f32).floor() as usize).min(mask_w.saturating_sub(1));
            let my0 = ((cv0 * mask_h as f32).floor() as usize).min(mask_h.saturating_sub(1));
            let mx1 = ((cu1 * mask_w as f32).ceil() as usize).clamp(mx0 + 1, mask_w);
            let my1 = ((cv1 * mask_h as f32).ceil() as usize).clamp(my0 + 1, mask_h);
            const BORDER_FADE: f32 = 0.06;

            for &part in parts {
                let (out_w, out_h, part_prob) =
                    extract_people_part_probability_map(&shape, &data, part)?;
                let Some(canvas) = canvases.get_mut(&part) else {
                    continue;
                };
                for y in my0..my1 {
                    let v = (y as f32 + 0.5) / mask_h as f32;
                    let lv = ((v - cv0) / cv_span).clamp(0.0, 1.0);
                    let mut fade_y = 1.0f32;
                    if cv0 > 1e-3 {
                        fade_y = fade_y.min((lv / BORDER_FADE).clamp(0.0, 1.0));
                    }
                    if cv1 < 1.0 - 1e-3 {
                        fade_y = fade_y.min(((1.0 - lv) / BORDER_FADE).clamp(0.0, 1.0));
                    }

                    let row = y * mask_w;
                    for x in mx0..mx1 {
                        let u = (x as f32 + 0.5) / mask_w as f32;
                        let lu = ((u - cu0) / cu_span).clamp(0.0, 1.0);
                        let mut fade = fade_y;
                        if cu0 > 1e-3 {
                            fade = fade.min((lu / BORDER_FADE).clamp(0.0, 1.0));
                        }
                        if cu1 < 1.0 - 1e-3 {
                            fade = fade.min(((1.0 - lu) / BORDER_FADE).clamp(0.0, 1.0));
                        }
                        let p = sample_f32_map_bilinear(&part_prob, out_w, out_h, lu, lv) * fade;
                        let dst = &mut canvas[row + x];
                        if p > *dst {
                            *dst = p;
                        }
                    }
                }
            }
        }

        let n_faces = face_crops.len();
        let suffix = if n_faces == 1 { "face" } else { "faces" };
        let mut out = HashMap::with_capacity(canvases.len());
        for (part, canvas) in canvases {
            let label = format!(
                "ONNX {} ({}, {} {suffix}) • {provider}",
                spec.name,
                part.label(),
                n_faces
            );
            out.insert(part, (canvas, label));
        }
        return Ok(out);
    }

    // Full-frame inference (when 0 faces detected or running full-body HumanParsing).
    let input_data = resize_rgba16_to_nchw_f32(rgba16_srgb, sw, sh, in_w, in_h, mean, std);
    let input_tensor =
        create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], input_data)?;
    let outputs = guard
        .session
        .run(ort::inputs![input_tensor])
        .map_err(|e| AiError::Inference(format!("{} people parse run failed: {e}", spec.name)))?;
    if outputs.len() == 0 {
        return Err(AiError::Inference(
            "People parsing model returned zero outputs".to_owned(),
        ));
    }

    let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
    drop(outputs);
    drop(guard);
    let mut out = HashMap::with_capacity(parts.len());
    for &part in parts {
        let (out_w, out_h, part_prob) = extract_people_part_probability_map(&shape, &data, part)?;
        let mut resized = resize_f32_map_bilinear(&part_prob, out_w, out_h, mask_w, mask_h);
        if let Some(box_uv) = person_box_uv {
            apply_person_corridor_gate(&mut resized, mask_w, mask_h, box_uv);
        }
        let label = format!("ONNX {} ({}) • {provider}", spec.name, part.label());
        out.insert(part, (resized, label));
    }
    Ok(out)
}

/// Applies a smooth body/head spatial corridor gate centered on `box_uv` so per-person
/// full-frame segmentation (Body Skin / Clothes / Entire Person) isolates that individual.
fn apply_person_corridor_gate(prob: &mut [f32], w: usize, h: usize, box_uv: [f32; 4]) {
    let cx = 0.5 * (box_uv[0] + box_uv[2]);
    let cy = 0.5 * (box_uv[1] + box_uv[3]);
    let fw = (box_uv[2] - box_uv[0]).max(0.05);
    let fh = (box_uv[3] - box_uv[1]).max(0.05);
    let half_w = (fw * 2.1).clamp(0.14, 0.45);
    let top_v = (cy - fh * 1.4).max(0.0);
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;

    for y in 0..h {
        let v = (y as f32 + 0.5) / hf;
        let vy = if v >= top_v {
            1.0
        } else {
            ((v - (top_v - fh * 0.6)) / (fh * 0.6).max(0.01)).clamp(0.0, 1.0)
        };
        let row = y * w;
        for x in 0..w {
            let u = (x as f32 + 0.5) / wf;
            let du = (u - cx).abs();
            let hx = if du <= half_w * 0.72 {
                1.0
            } else {
                (1.0 - (du - half_w * 0.72) / (half_w * 0.55).max(0.01)).clamp(0.0, 1.0)
            };
            prob[row + x] *= hx * vy;
        }
    }
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn infer_people_part_prob_map(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    part: PeopleMaskPart,
    mask_w: usize,
    mask_h: usize,
    spec: &ModelSpec,
    model_path: &Path,
    models: &ModelManager,
) -> Result<(Vec<f32>, String), AiError> {
    let mut map = infer_people_parts_batch_prob_maps(
        rgba16_srgb,
        src_width,
        src_height,
        &[part],
        None,
        mask_w,
        mask_h,
        spec,
        model_path,
        models,
    )?;
    map.remove(&part)
        .ok_or_else(|| AiError::Inference("People parsing batch returned no map".to_owned()))
}

/// Computes a generous head+shoulders square UV crop around a detected face box `box_uv`
/// (`side = (fw.max(fh) * 2.6).clamp(0.18, 1.0)`, centered horizontally, shifted `+0.10*fh`
/// downward to include full hair, chin, and neck, clamped inside `[0, 1]`).
fn compute_face_head_crop_uv(box_uv: [f32; 4]) -> [f32; 4] {
    let fw = (box_uv[2] - box_uv[0]).max(0.01);
    let fh = (box_uv[3] - box_uv[1]).max(0.01);
    let side = (fw.max(fh) * 2.6).clamp(0.18, 1.0);
    let half = 0.5 * side;
    let cx = 0.5 * (box_uv[0] + box_uv[2]);
    let cy = 0.5 * (box_uv[1] + box_uv[3]) + 0.10 * fh;

    let mut u0 = cx - half;
    let mut u1 = cx + half;
    if u0 < 0.0 {
        u1 = (u1 - u0).min(1.0);
        u0 = 0.0;
    }
    if u1 > 1.0 {
        u0 = (u0 - (u1 - 1.0)).max(0.0);
        u1 = 1.0;
    }

    let mut v0 = cy - half;
    let mut v1 = cy + half;
    if v0 < 0.0 {
        v1 = (v1 - v0).min(1.0);
        v0 = 0.0;
    }
    if v1 > 1.0 {
        v0 = (v0 - (v1 - 1.0)).max(0.0);
        v1 = 1.0;
    }

    [u0, v0, u1, v1]
}

/// Runs ONNX multi-part human/portrait parsing (`SegFormer-B5 Face Parsing` / `SegFormer-B2 Human/Clothes`),
/// refines with 3-channel RGB color-guided filtering, and returns the quantized [`GeneratedMask`].
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn infer_people_part_mask(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    part: PeopleMaskPart,
    mask_dim: u32,
    spec: &ModelSpec,
    model_path: &Path,
    models: &ModelManager,
) -> Result<GeneratedMask, AiError> {
    let start = Instant::now();
    let (mask_w, mask_h) = compute_target_dims(src_width, src_height, mask_dim);
    let (prob, engine_label) = infer_people_part_prob_map(
        rgba16_srgb,
        src_width,
        src_height,
        part,
        mask_w,
        mask_h,
        spec,
        model_path,
        models,
    )?;

    let rgb_guide = extract_rgb_preview(
        rgba16_srgb,
        src_width as usize,
        src_height as usize,
        mask_w,
        mask_h,
    );
    let radius = (mask_w.min(mask_h) / 64).clamp(3, 10);
    let refined = guided_filter_rgb(&rgb_guide, &prob, mask_w, mask_h, radius, 0.0015);

    Ok(GeneratedMask {
        target: AiMaskTarget::Subject,
        width: mask_w as u32,
        height: mask_h as u32,
        alpha_r8: quantize_u8(&refined),
        engine_label,
        elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
    })
}

fn extract_people_part_probability_map(
    shape: &[i64],
    data: &[f32],
    part: PeopleMaskPart,
) -> Result<(usize, usize, Vec<f32>), AiError> {
    if shape.len() == 4 && shape[1] >= 3 {
        let classes = shape[1] as usize;
        let h = shape[2];
        let w = shape[3];
        if h <= 0 || w <= 0 {
            return Err(AiError::Inference(format!(
                "Invalid people parsing output dims: {:?}",
                shape
            )));
        }
        let (w, h) = (w as usize, h as usize);
        let hw = w * h;
        if data.len() < classes * hw {
            return Err(AiError::Inference(format!(
                "People parsing output buffer too small: got {}, expected {}",
                data.len(),
                classes * hw
            )));
        }

        if let Some(target_classes) = people_part_class_indices(classes, part) {
            return Ok((w, h, softmax_class_sum(data, classes, hw, target_classes)));
        }

        let idx = (match part {
            PeopleMaskPart::EntirePerson => 1,
            PeopleMaskPart::FaceSkin => 1,
            PeopleMaskPart::BodySkin => 2,
            PeopleMaskPart::Eyebrows => 6,
            PeopleMaskPart::Eyes | PeopleMaskPart::EyeSclera | PeopleMaskPart::IrisPupil => 3,
            PeopleMaskPart::Lips => 4,
            PeopleMaskPart::Teeth => 10,
            PeopleMaskPart::Hair | PeopleMaskPart::FacialHair => 5,
            PeopleMaskPart::Clothes => 6,
        })
        .min(classes - 1);
        Ok((w, h, softmax_class_sum(data, classes, hw, &[idx])))
    } else {
        let (w, h, slice) = extract_single_channel_map(shape, data)?;
        Ok((w, h, normalize_probability_map(slice)))
    }
}

fn softmax_class_sum(
    data: &[f32],
    classes: usize,
    hw: usize,
    target_classes: &[usize],
) -> Vec<f32> {
    let mut probs = vec![0.0f32; hw];
    probs.par_iter_mut().enumerate().for_each(|(idx, dst)| {
        let mut max_logit = f32::NEG_INFINITY;
        for c in 0..classes {
            let v = data[c * hw + idx];
            if v.is_finite() && v > max_logit {
                max_logit = v;
            }
        }
        if !max_logit.is_finite() {
            *dst = 0.0;
            return;
        }
        let mut sum_exp = 0.0f32;
        for c in 0..classes {
            let v = data[c * hw + idx];
            if v.is_finite() {
                sum_exp += (v - max_logit).exp();
            }
        }
        if sum_exp <= 0.0 {
            *dst = 0.0;
            return;
        }
        let mut target_exp = 0.0f32;
        for &tc in target_classes {
            if tc < classes {
                let v = data[tc * hw + idx];
                if v.is_finite() {
                    target_exp += (v - max_logit).exp();
                }
            }
        }
        *dst = (target_exp / sum_exp).clamp(0.0, 1.0);
    });
    probs
}

/// Runs tiled 2x ONNX Super Resolution (`Real-ESRGAN x2 Compact` / `FP16`) over a Linear Rec.2020
/// image with cosine-feathered tile overlap and preserved HDR residual.
pub(crate) fn infer_super_resolution_2x(
    decoded: &DecodedImage,
    orig_linear: &[[f32; 3]],
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<(DecodedImage, String), AiError> {
    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let out_w = w * 2;
    let out_h = h * 2;

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();

    let default_tile =
        if spec.recommended_tile_size > 256 && !provider_supports_large_tiles(guard.provider) {
            256
        } else {
            spec.recommended_tile_size.max(64) as usize
        };
    let (tile_w, tile_h) = resolve_input_hw(&guard.session, default_tile, default_tile);
    let overlap_x = 16usize.min(tile_w / 4);
    let overlap_y = 16usize.min(tile_h / 4);
    let stride_x = (tile_w - overlap_x).max(1);
    let stride_y = (tile_h - overlap_y).max(1);

    let xs = tile_starts(w, tile_w, stride_x);
    let ys = tile_starts(h, tile_h, stride_y);
    let out_n = out_w * out_h;
    let mut accum = vec![[0.0f32; 3]; out_n];
    let mut weight_sum = vec![0.0f32; out_n];

    let tile_hw = tile_w * tile_h;
    let (mean, std) = spec.normalization.mean_std();
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];

    for &ty in &ys {
        let valid_h = tile_h.min(h.saturating_sub(ty));
        let wy = make_tile_axis_weights(tile_h * 2, overlap_y * 2, ty > 0, ty + tile_h < h);

        for &tx in &xs {
            let valid_w = tile_w.min(w.saturating_sub(tx));
            let wx = make_tile_axis_weights(tile_w * 2, overlap_x * 2, tx > 0, tx + tile_w < w);

            // Convert Linear Rec.2020 -> sRGB on-the-fly per tile so no full-image `srgb_in`
            // buffer is kept alive alongside the 2x output accumulators.
            let mut tile_in = vec![0.0f32; 3 * tile_hw];
            for ly in 0..tile_h {
                let sy = (ty + ly).min(h - 1);
                let row_off = sy * w;
                let dst_row = ly * tile_w;
                for lx in 0..tile_w {
                    let sx = (tx + lx).min(w - 1);
                    let lin_srgb = REC2020_TO_SRGB.mul_vec(orig_linear[row_off + sx]);
                    let px = [
                        linear_to_srgb(sanitize_unit(lin_srgb[0])),
                        linear_to_srgb(sanitize_unit(lin_srgb[1])),
                        linear_to_srgb(sanitize_unit(lin_srgb[2])),
                    ];
                    let dst_idx = dst_row + lx;
                    tile_in[dst_idx] = (px[0] - mean[0]) * inv_std[0];
                    tile_in[tile_hw + dst_idx] = (px[1] - mean[1]) * inv_std[1];
                    tile_in[2 * tile_hw + dst_idx] = (px[2] - mean[2]) * inv_std[2];
                }
            }

            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, tile_h, tile_w], tile_in)?;
            let outputs = guard.session.run(ort::inputs![input_tensor]).map_err(|e| {
                AiError::Inference(format!("{} SR tile run failed: {e}", spec.name))
            })?;
            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "Super Resolution model returned zero outputs".to_owned(),
                ));
            }

            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
            let (raw_ow, raw_oh) = validate_rgb_nchw_output(&shape, data.len())?;
            let raw_hw = raw_ow * raw_oh;
            let mut tile_rgb = vec![[0.0f32; 3]; raw_hw];
            for i in 0..raw_hw {
                tile_rgb[i] = [
                    sanitize_unit(data[i]),
                    sanitize_unit(data[raw_hw + i]),
                    sanitize_unit(data[2 * raw_hw + i]),
                ];
            }

            // Normalize any 1x/4x model output smoothly to exact 2x tile resolution.
            let target_tw = tile_w * 2;
            let target_th = tile_h * 2;
            let tile_2x = if raw_ow == target_tw && raw_oh == target_th {
                tile_rgb
            } else {
                resize_rgb_f32_bilinear(&tile_rgb, raw_ow, raw_oh, target_tw, target_th)
            };

            let copy_w = (valid_w * 2).min(out_w.saturating_sub(tx * 2));
            let copy_h = (valid_h * 2).min(out_h.saturating_sub(ty * 2));
            for (ly, &w_y) in wy.iter().enumerate().take(copy_h) {
                let dy = ty * 2 + ly;
                let dst_row = dy * out_w;
                let src_row = ly * target_tw;
                for (lx, &w_x) in wx.iter().enumerate().take(copy_w) {
                    let dx = tx * 2 + lx;
                    let w_xy = w_x * w_y;
                    let px = tile_2x[src_row + lx];
                    let d_idx = dst_row + dx;
                    accum[d_idx][0] += px[0] * w_xy;
                    accum[d_idx][1] += px[1] * w_xy;
                    accum[d_idx][2] += px[2] * w_xy;
                    weight_sum[d_idx] += w_xy;
                }
            }
        }
    }

    // Release session lock before parallel finalization.
    drop(guard);

    // Sample HDR residual bilinearly on-the-fly and pack `rgba_f16` directly from
    // `accum`/`weight_sum` in parallel without allocating `res_2x` or `out_linear`.
    let mut rgba_f16 = vec![0u16; out_n * 4];
    let one_f16 = f16::from_f32(1.0).to_bits();
    let scale_x = w as f32 / out_w as f32;
    let scale_y = h as f32 / out_h as f32;
    let max_src_x = w.saturating_sub(1) as f32;
    let max_src_y = h.saturating_sub(1) as f32;

    rgba_f16
        .par_chunks_exact_mut(out_w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_src_y);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            let r0 = y0 * w;
            let r1 = y1 * w;
            let out_row = y * out_w;

            for x in 0..out_w {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_src_x);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;
                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;

                let c00 = linear_srgb_residual(orig_linear[r0 + x0]);
                let c10 = linear_srgb_residual(orig_linear[r0 + x1]);
                let c01 = linear_srgb_residual(orig_linear[r1 + x0]);
                let c11 = linear_srgb_residual(orig_linear[r1 + x1]);
                let res = [
                    c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
                    c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
                    c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
                ];

                let i = out_row + x;
                let inv_w = 1.0 / weight_sum[i].max(1e-6);
                let sr_srgb = [
                    sanitize_unit(accum[i][0] * inv_w),
                    sanitize_unit(accum[i][1] * inv_w),
                    sanitize_unit(accum[i][2] * inv_w),
                ];
                let lin_srgb = [
                    srgb_to_linear(sr_srgb[0]) + res[0],
                    srgb_to_linear(sr_srgb[1]) + res[1],
                    srgb_to_linear(sr_srgb[2]) + res[2],
                ];
                let rec = SRGB_TO_REC2020.mul_vec(lin_srgb);
                let d = x * 4;
                dst_row[d] = sanitize_f16_bits(rec[0]);
                dst_row[d + 1] = sanitize_f16_bits(rec[1]);
                dst_row[d + 2] = sanitize_f16_bits(rec[2]);
                dst_row[d + 3] = one_f16;
            }
        });

    drop(accum);
    drop(weight_sum);

    let engine_label = format!("ONNX {} • {provider}", spec.name);
    let metadata = build_sr_metadata(&decoded.metadata, out_w as u32, out_h as u32, &engine_label);

    info!(
        "Neural Super Resolution 2x {} ({}x{} -> {}x{}) in {:.1} ms via {}",
        metadata.display_name,
        decoded.width,
        decoded.height,
        out_w,
        out_h,
        start.elapsed().as_secs_f32() * 1000.0,
        engine_label
    );

    let out_img = DecodedImage {
        width: out_w as u32,
        height: out_h as u32,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata,
    };
    Ok((out_img, engine_label))
}

fn resize_rgb_f32_bilinear(
    src: &[[f32; 3]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<[f32; 3]> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![[0.0f32; 3]; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    for y in 0..dst_h {
        let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;
        let r0 = y0 * src_w;
        let r1 = y1 * src_w;
        let dst_row = y * dst_w;

        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let c00 = src[r0 + x0];
            let c10 = src[r0 + x1];
            let c01 = src[r1 + x0];
            let c11 = src[r1 + x1];
            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;

            out[dst_row + x] = [
                c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
                c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
                c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
            ];
        }
    }

    out
}

/// Runs OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`) neural face detection on an
/// `rgb8` image and returns normalized `[u0, v0, u1, v1]` face detections after IoU NMS (`0.35`).
pub(crate) fn infer_yunet_faces(
    rgb8: &[u8],
    width: u32,
    height: u32,
    model_path: &Path,
    score_thresh: f32,
) -> Result<Vec<DetectedFace>, AiError> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgb8.len() < w.saturating_mul(h).saturating_mul(3) {
        return Ok(Vec::new());
    }

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (in_w, in_h) = resolve_input_hw(&guard.session, 320, 320);

    // YuNet expects BGR float32 in [0..255] NCHW layout; letterbox non-square images
    // into (in_w, in_h) preserving aspect ratio so faces are never distorted.
    let (bgr_nchw, pad_x, pad_y, scaled_w, scaled_h) =
        letterbox_rgb8_to_bgr_nchw_f32(rgb8, w, h, in_w, in_h);
    let output_names: Vec<String> = guard
        .session
        .outputs()
        .iter()
        .map(|o| o.name().to_owned())
        .collect();

    let input_tensor =
        create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], bgr_nchw)?;
    let outputs = guard
        .session
        .run(ort::inputs![input_tensor])
        .map_err(|e| AiError::Inference(format!("YuNet face detection run failed: {e}")))?;

    if outputs.len() < 9 {
        return Err(AiError::Inference(format!(
            "YuNet expected at least 9 output tensors (cls/obj/bbox across strides 8/16/32), got {}",
            outputs.len()
        )));
    }

    let find_output_idx = |expected_name: &str, fallback_idx: usize| -> Option<usize> {
        output_names
            .iter()
            .position(|name| name == expected_name)
            .or_else(|| (fallback_idx < outputs.len()).then_some(fallback_idx))
    };

    let thresh = score_thresh.clamp(0.01, 0.999);
    let mut candidates: Vec<(f32, [f32; 4])> = Vec::new();
    let strides = [8usize, 16, 32];

    for (s_idx, &stride) in strides.iter().enumerate() {
        let Some(cls_idx) = find_output_idx(&format!("cls_{stride}"), s_idx) else {
            continue;
        };
        let Some(obj_idx) = find_output_idx(&format!("obj_{stride}"), 3 + s_idx) else {
            continue;
        };
        let Some(bbox_idx) = find_output_idx(&format!("bbox_{stride}"), 6 + s_idx) else {
            continue;
        };

        let (_, cls_data) = extract_tensor_as_f32(&outputs[cls_idx])?;
        let (_, obj_data) = extract_tensor_as_f32(&outputs[obj_idx])?;
        let (_, bbox_data) = extract_tensor_as_f32(&outputs[bbox_idx])?;

        let cols = in_w.div_ceil(stride).max(1);
        let rows = in_h.div_ceil(stride).max(1);
        let anchor_count = (rows * cols)
            .min(cls_data.len())
            .min(obj_data.len())
            .min(bbox_data.len() / 4);
        let stride_f = stride as f32;
        let inv_scaled_w = 1.0 / scaled_w.max(1.0);
        let inv_scaled_h = 1.0 / scaled_h.max(1.0);

        for idx in 0..anchor_count {
            let cls_v = cls_data[idx];
            let obj_v = obj_data[idx];
            if !cls_v.is_finite() || !obj_v.is_finite() {
                continue;
            }
            let score = (cls_v.clamp(0.0, 1.0) * obj_v.clamp(0.0, 1.0)).sqrt();
            if score < thresh {
                continue;
            }

            let anchor_x = (idx % cols) as f32;
            let anchor_y = (idx / cols) as f32;
            let b = idx * 4;
            let dx = bbox_data[b];
            let dy = bbox_data[b + 1];
            let dw = bbox_data[b + 2];
            let dh = bbox_data[b + 3];
            if !(dx.is_finite() && dy.is_finite() && dw.is_finite() && dh.is_finite()) {
                continue;
            }

            let cx = (anchor_x + dx) * stride_f;
            let cy = (anchor_y + dy) * stride_f;
            let bw = dw.clamp(-10.0, 10.0).exp() * stride_f;
            let bh = dh.clamp(-10.0, 10.0).exp() * stride_f;

            let u0 = (((cx - 0.5 * bw) - pad_x) * inv_scaled_w).clamp(0.0, 1.0);
            let v0 = (((cy - 0.5 * bh) - pad_y) * inv_scaled_h).clamp(0.0, 1.0);
            let u1 = (((cx + 0.5 * bw) - pad_x) * inv_scaled_w).clamp(0.0, 1.0);
            let v1 = (((cy + 0.5 * bh) - pad_y) * inv_scaled_h).clamp(0.0, 1.0);

            if u1 > u0 + 1e-4 && v1 > v0 + 1e-4 {
                candidates.push((score, [u0, v0, u1, v1]));
            }
        }
    }

    // Drop the session lock before building fallback appearance descriptors.
    drop(outputs);
    drop(guard);

    let kept_boxes = nms_boxes_uv(candidates, 0.35, 64);
    let mut faces: Vec<DetectedFace> = kept_boxes
        .into_iter()
        .map(|box_uv| DetectedFace {
            box_uv,
            embedding: compute_face_embedding_16_from_rgb8(rgb8, width, height, box_uv),
            neural_embedding: None,
        })
        .collect();

    faces.sort_by(|a, b| {
        a.box_uv[0]
            .total_cmp(&b.box_uv[0])
            .then_with(|| a.box_uv[1].total_cmp(&b.box_uv[1]))
    });
    Ok(faces)
}

/// Runs OpenCV Zoo SFace (`face_recognition_sface_2021dec.onnx`) on a face crop defined by
/// normalized UV coordinates `bbox_uv = [u0, v0, u1, v1]`, returning an L2-normalized 128-D
/// neural identity embedding.
pub(crate) fn infer_sface_embedding(
    rgb8: &[u8],
    width: u32,
    height: u32,
    bbox_uv: [f32; 4],
    model_path: &Path,
) -> Result<Vec<f32>, AiError> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgb8.len() < w.saturating_mul(h).saturating_mul(3) {
        return Err(AiError::Inference(
            "Invalid or empty RGB8 image buffer for SFace embedding".to_owned(),
        ));
    }

    let u0 = bbox_uv[0].clamp(0.0, 1.0);
    let v0 = bbox_uv[1].clamp(0.0, 1.0);
    let u1 = bbox_uv[2].clamp(0.0, 1.0);
    let v1 = bbox_uv[3].clamp(0.0, 1.0);
    if u1 <= u0 + 1e-5 || v1 <= v0 + 1e-5 {
        return Err(AiError::Inference(
            "Degenerate face bounding box for SFace embedding".to_owned(),
        ));
    }

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (in_w, in_h) = resolve_input_hw(&guard.session, 112, 112);

    // SFace expects 112x112 BGR float32 [0..255] NCHW.
    let bgr_nchw = resize_rgb8_crop_to_bgr_nchw_f32(rgb8, w, h, [u0, v0, u1, v1], in_w, in_h);
    let input_tensor =
        create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], bgr_nchw)?;
    let outputs = guard
        .session
        .run(ort::inputs![input_tensor])
        .map_err(|e| AiError::Inference(format!("SFace embedding run failed: {e}")))?;

    if outputs.len() == 0 {
        return Err(AiError::Inference(
            "SFace model returned zero outputs".to_owned(),
        ));
    }

    let (_, mut embedding) = extract_tensor_as_f32(&outputs[0])?;
    if embedding.is_empty() {
        return Err(AiError::Inference(
            "SFace model returned an empty embedding vector".to_owned(),
        ));
    }

    let mut norm_sq = 0.0f32;
    for v in &mut embedding {
        if !v.is_finite() {
            *v = 0.0;
        }
        norm_sq += *v * *v;
    }
    let norm = norm_sq.sqrt();
    if norm <= 1e-8 {
        return Err(AiError::Inference(
            "SFace model produced a zero-norm embedding".to_owned(),
        ));
    }
    let inv_norm = 1.0 / norm;
    for v in &mut embedding {
        *v *= inv_norm;
    }

    Ok(embedding)
}

/// Letterboxes an `rgb8` image into a `(dst_w, dst_h)` **BGR float32 `[0.0 ..= 255.0]` NCHW**
/// tensor preserving aspect ratio with centered black padding.
///
/// Returns `(bgr_nchw, pad_x, pad_y, scaled_w, scaled_h)` in destination pixel coordinates so
/// detected boxes can be mapped cleanly back to `[0..1]` UV coordinates in the original image.
fn letterbox_rgb8_to_bgr_nchw_f32(
    rgb8: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<f32>, f32, f32, f32, f32) {
    let hw = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * hw];
    let scale = (dst_w as f32 / src_w.max(1) as f32).min(dst_h as f32 / src_h.max(1) as f32);
    let scaled_w = ((src_w as f32 * scale).round() as usize).clamp(1, dst_w);
    let scaled_h = ((src_h as f32 * scale).round() as usize).clamp(1, dst_h);
    let pad_x = (dst_w - scaled_w) / 2;
    let pad_y = (dst_h - scaled_h) / 2;

    let max_x = src_w.saturating_sub(1) as f32;
    let max_y = src_h.saturating_sub(1) as f32;
    let inv_scale_x = src_w as f32 / scaled_w as f32;
    let inv_scale_y = src_h as f32 / scaled_h as f32;

    for y in 0..scaled_h {
        let fy = ((y as f32 + 0.5) * inv_scale_y - 0.5).clamp(0.0, max_y);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;
        let row0 = y0 * src_w;
        let row1 = y1 * src_w;
        let dst_row = (pad_y + y) * dst_w;

        for x in 0..scaled_w {
            let fx = ((x as f32 + 0.5) * inv_scale_x - 0.5).clamp(0.0, max_x);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;

            let i00 = (row0 + x0) * 3;
            let i10 = (row0 + x1) * 3;
            let i01 = (row1 + x0) * 3;
            let i11 = (row1 + x1) * 3;

            let r = rgb8[i00] as f32 * w00
                + rgb8[i10] as f32 * w10
                + rgb8[i01] as f32 * w01
                + rgb8[i11] as f32 * w11;
            let g = rgb8[i00 + 1] as f32 * w00
                + rgb8[i10 + 1] as f32 * w10
                + rgb8[i01 + 1] as f32 * w01
                + rgb8[i11 + 1] as f32 * w11;
            let b = rgb8[i00 + 2] as f32 * w00
                + rgb8[i10 + 2] as f32 * w10
                + rgb8[i01 + 2] as f32 * w01
                + rgb8[i11 + 2] as f32 * w11;

            let dst_idx = dst_row + pad_x + x;
            out[dst_idx] = b;
            out[hw + dst_idx] = g;
            out[2 * hw + dst_idx] = r;
        }
    }

    (
        out,
        pad_x as f32,
        pad_y as f32,
        scaled_w as f32,
        scaled_h as f32,
    )
}

/// Bilinearly samples a normalized UV sub-rectangle `[u0, v0, u1, v1]` from an `rgb8` image
/// into a `(dst_w, dst_h)` **BGR float32 `[0.0 ..= 255.0]` NCHW** tensor (`[1, 3, dst_h, dst_w]`).
fn resize_rgb8_crop_to_bgr_nchw_f32(
    rgb8: &[u8],
    src_w: usize,
    src_h: usize,
    crop_uv: [f32; 4],
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let hw = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * hw];

    let x_start = crop_uv[0].clamp(0.0, 1.0) * src_w as f32;
    let y_start = crop_uv[1].clamp(0.0, 1.0) * src_h as f32;
    let crop_w =
        ((crop_uv[2].clamp(0.0, 1.0) - crop_uv[0].clamp(0.0, 1.0)).max(1e-5)) * src_w as f32;
    let crop_h =
        ((crop_uv[3].clamp(0.0, 1.0) - crop_uv[1].clamp(0.0, 1.0)).max(1e-5)) * src_h as f32;

    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;
    let scale_x = crop_w / dst_w.max(1) as f32;
    let scale_y = crop_h / dst_h.max(1) as f32;

    for y in 0..dst_h {
        let fy = (y_start + (y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;
        let row0 = y0 * src_w;
        let row1 = y1 * src_w;
        let dst_row = y * dst_w;

        for x in 0..dst_w {
            let fx = (x_start + (x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;

            let i00 = (row0 + x0) * 3;
            let i10 = (row0 + x1) * 3;
            let i01 = (row1 + x0) * 3;
            let i11 = (row1 + x1) * 3;

            let r = rgb8[i00] as f32 * w00
                + rgb8[i10] as f32 * w10
                + rgb8[i01] as f32 * w01
                + rgb8[i11] as f32 * w11;
            let g = rgb8[i00 + 1] as f32 * w00
                + rgb8[i10 + 1] as f32 * w10
                + rgb8[i01 + 1] as f32 * w01
                + rgb8[i11 + 1] as f32 * w11;
            let b = rgb8[i00 + 2] as f32 * w00
                + rgb8[i10 + 2] as f32 * w10
                + rgb8[i01 + 2] as f32 * w01
                + rgb8[i11 + 2] as f32 * w11;

            let dst_idx = dst_row + x;
            // BGR order in [0..255]
            out[dst_idx] = b;
            out[hw + dst_idx] = g;
            out[2 * hw + dst_idx] = r;
        }
    }

    out
}

fn iou_uv(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union > 1e-8 { inter / union } else { 0.0 }
}

fn nms_boxes_uv(
    mut candidates: Vec<(f32, [f32; 4])>,
    iou_thresh: f32,
    max_keep: usize,
) -> Vec<[f32; 4]> {
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut kept: Vec<[f32; 4]> = Vec::new();
    for (_, cand) in candidates {
        if kept.iter().all(|&prev| iou_uv(prev, cand) <= iou_thresh) {
            kept.push(cand);
            if kept.len() >= max_keep {
                break;
            }
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use ort::value::{Shape, SymbolicDimensions};

    #[test]
    fn session_lease_refreshes_last_used_on_completion_drop() {
        let acquired_ns = session_now_ns();
        let last_used_ns = Arc::new(AtomicU64::new(acquired_ns));
        let cached = Arc::new(Mutex::new(()));

        let lease = SessionLease {
            cached: Arc::clone(&cached),
            last_used_ns: Arc::clone(&last_used_ns),
        };
        assert_eq!(Arc::strong_count(&cached), 2);
        // Deref lets callers lock the underlying session seamlessly.
        let _guard = lease
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        drop(_guard);

        // Simulate a long-running inference exceeding the idle threshold.
        std::thread::sleep(Duration::from_millis(35));
        assert_eq!(last_used_ns.load(Ordering::Acquire), acquired_ns);

        // Dropping the lease at inference completion refreshes `last_used_ns` atomically.
        drop(lease);
        assert_eq!(Arc::strong_count(&cached), 1);
        fence(Ordering::Acquire);
        let completed_ns = last_used_ns.load(Ordering::Acquire);
        assert!(
            completed_ns > acquired_ns,
            "expected completion timestamp ({completed_ns}) > acquisition timestamp ({acquired_ns})"
        );

        let completed_at = epoch_ns_to_instant(completed_ns);
        // Idle time measured from completion is tiny (far below the 35 ms inference duration).
        assert!(
            completed_at.elapsed() < Duration::from_millis(25),
            "session should appear freshly used immediately after lease drop"
        );
    }

    #[test]
    fn sam_embedding_arc_slice_creates_zero_copy_fp32_and_typed_tensors() {
        let _ = get_ort_env().expect("ORT env should initialize");

        let emb = Arc::new(vec![1.25f32, -2.5, 3.75, 4.0]);
        let emb_hit = Arc::clone(&emb);
        assert!(Arc::ptr_eq(&emb, &emb_hit));

        let fp32_dtype = ValueType::Tensor {
            ty: TensorElementType::Float32,
            shape: Shape::new([1, 2, 2]),
            dimension_symbols: SymbolicDimensions::new([
                String::new(),
                String::new(),
                String::new(),
            ]),
        };
        let fp32_val =
            create_typed_tensor_from_slice(&fp32_dtype, vec![1, 2, 2], emb_hit.as_slice())
                .expect("FP32 tensor view creation should succeed");
        assert!(
            matches!(fp32_val, SessionInputValue::View(_)),
            "FP32 slice should produce a zero-copy borrowed TensorRef view"
        );
        let (shape, extracted) = extract_tensor_as_f32(&fp32_val).expect("extract FP32 view");
        assert_eq!(shape, vec![1, 2, 2]);
        assert_eq!(extracted, *emb);

        let fp16_dtype = ValueType::Tensor {
            ty: TensorElementType::Float16,
            shape: Shape::new([1, 2, 2]),
            dimension_symbols: SymbolicDimensions::new([
                String::new(),
                String::new(),
                String::new(),
            ]),
        };
        let fp16_val =
            create_typed_tensor_from_slice(&fp16_dtype, vec![1, 2, 2], emb_hit.as_slice())
                .expect("FP16 tensor creation should succeed");
        let (shape16, extracted16) = extract_tensor_as_f32(&fp16_val).expect("extract FP16");
        assert_eq!(shape16, vec![1, 2, 2]);
        assert_eq!(extracted16, *emb);
    }

    #[test]
    fn rawnind_gain_clamps_extreme_values() {
        let pw = 8usize;
        let ph = 8usize;
        let packed_plane = pw * ph;
        let out_w = pw * 2;
        let out_h = ph * 2;
        let out_plane = out_w * out_h;
        let bounds = (0, 0, pw, ph);

        // Source Bayer CFA sites all at 0.5.
        let packed_input = vec![0.5f32; 4 * packed_plane];

        // Case 1: Model output tiny (5e-8) -> raw LS gain = 1e7 -> clamped to 1e4.
        let mut out_tiny = vec![5e-8f32; 3 * out_plane];
        let g_high = recover_rawnind_gain(&packed_input, &mut out_tiny, pw, ph, bounds).unwrap();
        assert!(
            (g_high - 1e4).abs() < 1e-6,
            "expected runaway high RawNIND gain clamped to 1e4, got {g_high}"
        );

        // Case 2: Model output huge (1e10) -> raw LS gain = 5e-11 -> clamped to 1e-9.
        let mut out_huge = vec![1e10f32; 3 * out_plane];
        let g_low = recover_rawnind_gain(&packed_input, &mut out_huge, pw, ph, bounds).unwrap();
        assert!(
            (g_low - 1e-9).abs() < 1e-15,
            "expected extreme tiny RawNIND gain clamped to 1e-9, got {g_low:e}"
        );

        // Case 3: Extreme negative model output (-5e-8) -> raw LS gain = -1e7 -> clamped to -1e4.
        let mut out_neg = vec![-5e-8f32; 3 * out_plane];
        let g_neg = recover_rawnind_gain(&packed_input, &mut out_neg, pw, ph, bounds).unwrap();
        assert!(
            (g_neg + 1e4).abs() < 1e-6,
            "expected runaway negative RawNIND gain clamped to -1e4, got {g_neg}"
        );

        // Case 4: Linear Rec.2020 denoise gain sanitizer strictly guards (0, inf) into [0.1, 10.0].
        assert_eq!(sanitize_denoise_gain(f64::NAN), 1.0);
        assert_eq!(sanitize_denoise_gain(f64::INFINITY), 1.0);
        assert_eq!(sanitize_denoise_gain(0.0), 1.0);
        assert_eq!(sanitize_denoise_gain(-3.0), 1.0);
        assert_eq!(sanitize_denoise_gain(0.005), 0.1);
        assert_eq!(sanitize_denoise_gain(500.0), 10.0);
        assert!((sanitize_denoise_gain(2.25) - 2.25).abs() < 1e-12);
    }

    #[test]
    fn maxpool_mask_downsample_preserves_one_pixel_wire() {
        let src_w = 1024usize;
        let src_h = 1024usize;
        let mut mask = vec![0.0f32; src_w * src_h];
        // Draw a 1px horizontal wire across y = 511.
        for x in 0..src_w {
            mask[511 * src_w + x] = 1.0;
        }
        let down = resize_mask_maxpool_or_bilinear(&mask, src_w, src_h, 256, 256);
        let max_on_row = (0..256).map(|x| down[127 * 256 + x]).fold(0.0f32, f32::max);
        assert_eq!(
            max_on_row, 1.0,
            "1px wire must survive 4x downsampling via max-pooling"
        );
    }

    #[test]
    fn yunet_letterbox_preserves_aspect_ratio() {
        // 640x320 (2:1 landscape) into 320x320 -> scaled 320x160, pad_x=0, pad_y=80.
        let rgb8 = vec![128u8; 640 * 320 * 3];
        let (tensor, pad_x, pad_y, scaled_w, scaled_h) =
            letterbox_rgb8_to_bgr_nchw_f32(&rgb8, 640, 320, 320, 320);
        assert_eq!(tensor.len(), 3 * 320 * 320);
        assert_eq!(pad_x, 0.0);
        assert_eq!(pad_y, 80.0);
        assert_eq!(scaled_w, 320.0);
        assert_eq!(scaled_h, 160.0);
        // Top padding bar must be 0, interior must be ~128.
        assert_eq!(tensor[0], 0.0);
        assert!((tensor[160 * 320 + 160] - 128.0).abs() < 1e-3);
    }
}
