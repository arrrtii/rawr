//! In-process ONNX Runtime 9-channel latent diffusion inpainting pipeline,
//! lease-based warm session cache, and ONNX output tensor validators.

#[cfg(feature = "onnx")]
use super::roi::{
    choose_model_dimensions, resize_mask_f32_bilinear, resize_rgb_bicubic, resize_rgb_bilinear,
};
#[cfg(feature = "onnx")]
use super::scheduler::sample_standard_normal;
#[cfg(feature = "onnx")]
use super::{DpmPlusPlus2MKarrasScheduler, GenerativeFillProgress, RoiVariantsResult};
#[cfg(feature = "onnx")]
use crate::clip_bpe::{CLIP_MAX_TOKENS, ClipBpeTokenizer};
#[cfg(feature = "onnx")]
use crate::host_spec::GenerativeFillAutoProfile;
#[cfg(feature = "onnx")]
use crate::masks::box_blur;
use crate::models::AiError;
#[cfg(feature = "onnx")]
use std::fs;
#[cfg(feature = "onnx")]
use std::path::{Path, PathBuf};
#[cfg(feature = "onnx")]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
#[cfg(feature = "onnx")]
use std::sync::{Arc, Mutex, OnceLock, Weak};
#[cfg(feature = "onnx")]
use std::time::{Duration, Instant};
#[cfg(feature = "onnx")]
use tracing::{debug, info};

#[cfg(feature = "onnx")]
struct CachedGenFillPack {
    tokenizer: ClipBpeTokenizer,
    text_encoder: ort::session::Session,
    vae_encoder: ort::session::Session,
    unet: ort::session::Session,
    vae_decoder: ort::session::Session,
    provider_label: String,
}

#[cfg(feature = "onnx")]
struct GenFillCacheSlot {
    pack_dir: PathBuf,
    revision: u64,
    pack: Arc<Mutex<CachedGenFillPack>>,
    weight_bytes: u64,
    last_used_ns: Arc<AtomicU64>,
}

#[cfg(feature = "onnx")]
#[derive(Default)]
struct GenFillCacheState {
    current: Option<GenFillCacheSlot>,
    /// Tracks displaced or invalidated packs that are still pinned by an active worker lease
    /// so `gen_fill_session_stats()` accounts for every live resident session pack.
    displaced_leases: Vec<(Weak<Mutex<CachedGenFillPack>>, u64)>,
    invalidated_revision: u64,
}

/// RAII lease keeping the Generative Fill ONNX pack pinned while inference is in flight
/// and atomically refreshing `last_used_ns` on drop without holding the global cache mutex.
#[cfg(feature = "onnx")]
struct GenFillLease {
    pack: Arc<Mutex<CachedGenFillPack>>,
    last_used_ns: Arc<AtomicU64>,
}

#[cfg(feature = "onnx")]
impl Drop for GenFillLease {
    fn drop(&mut self) {
        self.last_used_ns
            .fetch_max(gen_fill_now_ns(), Ordering::AcqRel);
    }
}

#[cfg(feature = "onnx")]
static GEN_FILL_EPOCH: OnceLock<Instant> = OnceLock::new();
#[cfg(feature = "onnx")]
static GEN_FILL_CACHE: OnceLock<Mutex<GenFillCacheState>> = OnceLock::new();
/// Serializes cold-start ONNX pack loading across concurrent misses without ever holding
/// `GEN_FILL_CACHE` so UI idle checks remain nonblocking.
#[cfg(feature = "onnx")]
static GEN_FILL_LOAD_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

#[cfg(feature = "onnx")]
fn gen_fill_epoch() -> Instant {
    *GEN_FILL_EPOCH.get_or_init(Instant::now)
}

#[cfg(feature = "onnx")]
fn gen_fill_now_ns() -> u64 {
    Instant::now()
        .saturating_duration_since(gen_fill_epoch())
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

#[cfg(feature = "onnx")]
fn gen_fill_ns_to_instant(ns: u64) -> Instant {
    gen_fill_epoch() + Duration::from_nanos(ns)
}

#[cfg(feature = "onnx")]
fn gen_fill_cache() -> &'static Mutex<GenFillCacheState> {
    GEN_FILL_CACHE.get_or_init(|| Mutex::new(GenFillCacheState::default()))
}

#[cfg(feature = "onnx")]
fn gen_fill_load_lock() -> &'static Mutex<()> {
    GEN_FILL_LOAD_LOCK.get_or_init(|| Mutex::new(()))
}

/// Runs `f` while holding the cold-start Generative Fill load serialization lock so
/// directory deletion or reinstallation cannot race with an in-flight model load reading
/// stale on-disk weights under a post-eviction revision.
#[cfg(feature = "onnx")]
pub(crate) fn with_gen_fill_load_lock<T>(f: impl FnOnce() -> T) -> T {
    let _guard = gen_fill_load_lock()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    f()
}

#[cfg(feature = "onnx")]
fn drop_slot_in_background(slot: Option<GenFillCacheSlot>) {
    let Some(slot) = slot else {
        return;
    };
    let _ = std::thread::Builder::new()
        .name("rawr-genfill-drop".to_owned())
        .spawn(move || drop(slot));
}

#[cfg(feature = "onnx")]
fn pack_weight_bytes(pack_dir: &Path) -> u64 {
    [
        "text_encoder/model.onnx",
        "vae_encoder/model.onnx",
        "unet/model.onnx",
        "vae_decoder/model.onnx",
    ]
    .iter()
    .filter_map(|rel| fs::metadata(pack_dir.join(rel)).ok().map(|m| m.len()))
    .fold(0u64, u64::saturating_add)
}

/// Returns `(resident_pack_count, weight_bytes)` for the Generative Fill ONNX cache,
/// including any displaced packs still pinned by an in-flight worker lease.
#[cfg(feature = "onnx")]
pub(crate) fn gen_fill_session_stats() -> (usize, u64) {
    let mut guard = gen_fill_cache().lock().unwrap_or_else(|p| p.into_inner());
    guard
        .displaced_leases
        .retain(|(weak, _)| weak.strong_count() > 0);
    let mut count = guard.displaced_leases.len();
    let mut bytes = guard
        .displaced_leases
        .iter()
        .map(|(_, b)| *b)
        .fold(0u64, u64::saturating_add);
    if let Some(slot) = guard.current.as_ref() {
        count += 1;
        bytes = bytes.saturating_add(slot.weight_bytes);
    }
    (count, bytes)
}

/// Invalidates any cached Generative Fill pack stored in `pack_dir` (e.g., before deleting
/// or reinstalling weights into the same directory). Any currently leased pack finishes
/// cleanly while remaining accounted for in [`gen_fill_session_stats`].
#[cfg(feature = "onnx")]
pub(crate) fn evict_gen_fill_sessions_for_dir(pack_dir: &Path) {
    let evicted = {
        let mut guard = gen_fill_cache().lock().unwrap_or_else(|p| p.into_inner());
        guard.invalidated_revision = guard.invalidated_revision.wrapping_add(1);
        let matches = guard
            .current
            .as_ref()
            .is_some_and(|slot| slot.pack_dir == pack_dir);
        if matches {
            let slot = guard.current.take();
            if let Some(ref s) = slot
                && Arc::strong_count(&s.pack) > 1
            {
                guard
                    .displaced_leases
                    .push((Arc::downgrade(&s.pack), s.weight_bytes));
            }
            slot
        } else {
            None
        }
    };
    drop_slot_in_background(evicted);
}

/// Drops the cached Generative Fill ONNX sessions if idle for at least `max_idle` and not
/// currently borrowed by an active inference thread. Expensive session handles are dropped
/// off the calling thread so UI idle ticks never block.
#[cfg(feature = "onnx")]
pub(crate) fn evict_idle_gen_fill_sessions(max_idle: Duration) -> usize {
    let evicted = {
        let mut guard = gen_fill_cache().lock().unwrap_or_else(|p| p.into_inner());
        guard
            .displaced_leases
            .retain(|(weak, _)| weak.strong_count() > 0);
        let should_evict = guard.current.as_ref().is_some_and(|slot| {
            if Arc::strong_count(&slot.pack) != 1 {
                return false;
            }
            fence(Ordering::Acquire);
            let last_used = gen_fill_ns_to_instant(slot.last_used_ns.load(Ordering::Acquire));
            last_used.elapsed() >= max_idle
        });
        if should_evict {
            guard.current.take()
        } else {
            None
        }
    };
    if evicted.is_some() {
        drop_slot_in_background(evicted);
        info!("Evicted idle Generative Fill ONNX sessions");
        return 1;
    }
    0
}

/// Immediately drops any idle cached Generative Fill ONNX sessions to release VRAM/RAM
/// without blocking on or dropping an actively leased inference pack.
#[cfg(feature = "onnx")]
pub(crate) fn clear_gen_fill_sessions() -> usize {
    let evicted = {
        let mut guard = gen_fill_cache().lock().unwrap_or_else(|p| p.into_inner());
        let can_evict = guard
            .current
            .as_ref()
            .is_some_and(|slot| Arc::strong_count(&slot.pack) == 1);
        if can_evict {
            guard.current.take()
        } else {
            None
        }
    };
    let count = usize::from(evicted.is_some());
    drop_slot_in_background(evicted);
    count
}

pub(super) fn validate_clip_embeddings_tensor(
    shape: &[i64],
    data_len: usize,
    expected_batch: usize,
    expected_tokens: usize,
) -> Result<usize, AiError> {
    if shape.len() != 3
        || shape[0] != expected_batch as i64
        || shape[1] != expected_tokens as i64
        || shape[2] <= 0
    {
        return Err(AiError::Inference(format!(
            "CLIP text encoder returned unexpected shape {shape:?} (expected [{expected_batch}, {expected_tokens}, embed_dim])"
        )));
    }
    let embed_dim = shape[2] as usize;
    let expected_len = expected_batch
        .checked_mul(expected_tokens)
        .and_then(|n| n.checked_mul(embed_dim))
        .ok_or_else(|| AiError::Inference("CLIP embedding tensor size overflow".to_owned()))?;
    if data_len != expected_len {
        return Err(AiError::Inference(format!(
            "CLIP text encoder element count mismatch: got {data_len}, expected {expected_len}"
        )));
    }
    Ok(embed_dim)
}

pub(super) fn validate_vae_encoder_tensor(
    shape: &[i64],
    data_len: usize,
    lat_h: usize,
    lat_w: usize,
) -> Result<usize, AiError> {
    if shape.len() != 4
        || shape[0] != 1
        || shape[1] < 4
        || shape[2] != lat_h as i64
        || shape[3] != lat_w as i64
    {
        return Err(AiError::Inference(format!(
            "VAE encoder returned unexpected shape {shape:?} (expected [1, >=4, {lat_h}, {lat_w}])"
        )));
    }
    let required = 4usize
        .checked_mul(lat_h)
        .and_then(|n| n.checked_mul(lat_w))
        .ok_or_else(|| AiError::Inference("VAE encoder latent size overflow".to_owned()))?;
    let expected_total = (shape[1] as usize)
        .checked_mul(lat_h)
        .and_then(|n| n.checked_mul(lat_w))
        .ok_or_else(|| AiError::Inference("VAE encoder tensor size overflow".to_owned()))?;
    if data_len < required || data_len != expected_total {
        return Err(AiError::Inference(format!(
            "VAE encoder element count mismatch: got {data_len}, expected {expected_total} (need at least {required})"
        )));
    }
    Ok(required)
}

pub(super) fn validate_unet_tensor(
    shape: &[i64],
    data_len: usize,
    lat_h: usize,
    lat_w: usize,
) -> Result<usize, AiError> {
    if shape.len() != 4
        || shape[0] != 2
        || shape[1] != 4
        || shape[2] != lat_h as i64
        || shape[3] != lat_w as i64
    {
        return Err(AiError::Inference(format!(
            "UNet returned unexpected shape {shape:?} (expected [2, 4, {lat_h}, {lat_w}])"
        )));
    }
    let single_len = 4usize
        .checked_mul(lat_h)
        .and_then(|n| n.checked_mul(lat_w))
        .ok_or_else(|| AiError::Inference("UNet latent size overflow".to_owned()))?;
    let expected_total = single_len
        .checked_mul(2)
        .ok_or_else(|| AiError::Inference("UNet batch size overflow".to_owned()))?;
    if data_len != expected_total {
        return Err(AiError::Inference(format!(
            "UNet element count mismatch: got {data_len}, expected {expected_total}"
        )));
    }
    Ok(single_len)
}

pub(super) fn validate_vae_decoder_tensor(
    shape: &[i64],
    data_len: usize,
    model_h: usize,
    model_w: usize,
) -> Result<usize, AiError> {
    if shape.len() != 4
        || shape[0] != 1
        || shape[1] != 3
        || shape[2] != model_h as i64
        || shape[3] != model_w as i64
    {
        return Err(AiError::Inference(format!(
            "VAE decoder returned unexpected shape {shape:?} (expected [1, 3, {model_h}, {model_w}])"
        )));
    }
    let hw = model_h
        .checked_mul(model_w)
        .ok_or_else(|| AiError::Inference("VAE decoder image size overflow".to_owned()))?;
    let expected_total = hw
        .checked_mul(3)
        .ok_or_else(|| AiError::Inference("VAE decoder RGB size overflow".to_owned()))?;
    if data_len != expected_total {
        return Err(AiError::Inference(format!(
            "VAE decoder element count mismatch: got {data_len}, expected {expected_total}"
        )));
    }
    Ok(hw)
}

/// Option A (Default): In-process ONNX Runtime 9-channel latent diffusion inpainting with
/// warm session reuse (automatically evicted after idle timeout or on GPU memory release).
#[cfg(feature = "onnx")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_onnx_inpaint_pipeline(
    roi_rgb: &[[f32; 3]],
    roi_mask: &[f32],
    roi_w: usize,
    roi_h: usize,
    prompt: &str,
    negative_prompt: &str,
    num_variations: usize,
    base_seed: u64,
    steps: u32,
    guidance_scale: f32,
    pack_dir: &Path,
    model_name: &str,
    host_profile: &GenerativeFillAutoProfile,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(GenerativeFillProgress),
) -> RoiVariantsResult {
    use crate::onnx_engine::{build_session_from_file, create_typed_tensor, extract_tensor_as_f32};

    const VAE_SCALE: f32 = 0.18215;

    let target_edge = if roi_w.max(roi_h) >= 576 {
        host_profile.onnx_max_edge
    } else {
        512
    };
    let (model_w, model_h) = choose_model_dimensions(roi_w, roi_h, target_edge);
    let lat_w = model_w / 8;
    let lat_h = model_h / 8;
    let lat_hw = lat_w * lat_h;

    let try_lease = || -> Option<GenFillLease> {
        let guard = gen_fill_cache().lock().unwrap_or_else(|p| p.into_inner());
        guard.current.as_ref().and_then(|slot| {
            (slot.pack_dir == pack_dir && slot.revision == guard.invalidated_revision).then(|| {
                slot.last_used_ns
                    .fetch_max(gen_fill_now_ns(), Ordering::AcqRel);
                GenFillLease {
                    pack: Arc::clone(&slot.pack),
                    last_used_ns: Arc::clone(&slot.last_used_ns),
                }
            })
        })
    };

    let lease = match try_lease() {
        Some(existing) => existing,
        None => {
            // Single-flight cold load: serialize concurrent misses without blocking `GEN_FILL_CACHE`.
            let _load_guard = gen_fill_load_lock()
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(existing) = try_lease() {
                existing
            } else {
                let load_revision = gen_fill_cache()
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .invalidated_revision;
                on_progress(GenerativeFillProgress {
                    variation_index: 1,
                    variation_count: num_variations,
                    step: 0,
                    total_steps: steps,
                    stage: "Loading Generative Fill ONNX models...".to_owned(),
                });
                let tokenizer = ClipBpeTokenizer::from_files(
                    &pack_dir.join("tokenizer/vocab.json"),
                    &pack_dir.join("tokenizer/merges.txt"),
                )?;
                let (text_encoder, _) =
                    build_session_from_file(&pack_dir.join("text_encoder/model.onnx"))?;
                if cancel.load(Ordering::Acquire) {
                    return Err(AiError::Cancelled);
                }
                let (vae_encoder, _) =
                    build_session_from_file(&pack_dir.join("vae_encoder/model.onnx"))?;
                if cancel.load(Ordering::Acquire) {
                    return Err(AiError::Cancelled);
                }
                let (unet, unet_provider) =
                    build_session_from_file(&pack_dir.join("unet/model.onnx"))?;
                if cancel.load(Ordering::Acquire) {
                    return Err(AiError::Cancelled);
                }
                let (vae_decoder, _) =
                    build_session_from_file(&pack_dir.join("vae_decoder/model.onnx"))?;

                let new_pack = Arc::new(Mutex::new(CachedGenFillPack {
                    tokenizer,
                    text_encoder,
                    vae_encoder,
                    unet,
                    vae_decoder,
                    provider_label: unet_provider.label().to_owned(),
                }));
                let last_used_ns = Arc::new(AtomicU64::new(gen_fill_now_ns()));
                let weight_bytes = pack_weight_bytes(pack_dir);

                let previous = {
                    let mut guard = gen_fill_cache().lock().unwrap_or_else(|p| p.into_inner());
                    // Only install into cache if no deletion/reinstall invalidated this revision mid-load.
                    if guard.invalidated_revision == load_revision {
                        let prev = guard.current.replace(GenFillCacheSlot {
                            pack_dir: pack_dir.to_path_buf(),
                            revision: load_revision,
                            pack: Arc::clone(&new_pack),
                            weight_bytes,
                            last_used_ns: Arc::clone(&last_used_ns),
                        });
                        if let Some(ref old) = prev
                            && Arc::strong_count(&old.pack) > 1
                        {
                            guard
                                .displaced_leases
                                .push((Arc::downgrade(&old.pack), old.weight_bytes));
                        }
                        prev
                    } else {
                        guard
                            .displaced_leases
                            .push((Arc::downgrade(&new_pack), weight_bytes));
                        None
                    }
                };
                drop_slot_in_background(previous);

                GenFillLease {
                    pack: new_pack,
                    last_used_ns,
                }
            }
        }
    };

    let mut pack = lease.pack.lock().unwrap_or_else(|p| p.into_inner());

    // 1. Tokenize & encode positive + negative prompts with CLIP.
    on_progress(GenerativeFillProgress {
        variation_index: 1,
        variation_count: num_variations,
        step: 0,
        total_steps: steps,
        stage: "Encoding prompt (CLIP)...".to_owned(),
    });
    let uncond_ids = pack.tokenizer.encode_padded(negative_prompt);
    let cond_ids = pack.tokenizer.encode_padded(prompt);
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let mut token_batch_f32 = Vec::with_capacity(2 * CLIP_MAX_TOKENS);
    token_batch_f32.extend(uncond_ids.iter().map(|&id| id as f32));
    token_batch_f32.extend(cond_ids.iter().map(|&id| id as f32));

    let te_input_name = pack
        .text_encoder
        .inputs()
        .first()
        .map(|i| i.name().to_owned())
        .unwrap_or_else(|| "input_ids".to_owned());
    let te_dtype = pack
        .text_encoder
        .inputs()
        .first()
        .ok_or_else(|| AiError::Inference("CLIP text encoder has no inputs".to_owned()))?
        .dtype()
        .clone();
    let te_tensor = create_typed_tensor(&te_dtype, vec![2, CLIP_MAX_TOKENS], token_batch_f32)?;
    let te_outputs = pack
        .text_encoder
        .run(vec![(te_input_name, te_tensor)])
        .map_err(|e| AiError::Inference(format!("CLIP text encoder failed: {e}")))?;
    if te_outputs.len() == 0 {
        return Err(AiError::Inference(
            "CLIP text encoder produced no outputs".to_owned(),
        ));
    }
    let (emb_shape, text_embeds) = extract_tensor_as_f32(&te_outputs[0])?;
    drop(te_outputs);

    let embed_dim =
        validate_clip_embeddings_tensor(&emb_shape, text_embeds.len(), 2, CLIP_MAX_TOKENS)?;
    debug!(
        "CLIP text embeddings: shape={:?}, provider={}",
        emb_shape, pack.provider_label
    );
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    // 2. Encode masked image context with VAE encoder (slightly dilate mask by 2px so generated
    // pixels cleanly extend beneath the feathered compositing rim).
    on_progress(GenerativeFillProgress {
        variation_index: 1,
        variation_count: num_variations,
        step: 0,
        total_steps: steps,
        stage: "Encoding image context (VAE)...".to_owned(),
    });
    let resized_rgb = resize_rgb_bilinear(roi_rgb, roi_w, roi_h, model_w, model_h);
    let raw_resized_mask = resize_mask_f32_bilinear(roi_mask, roi_w, roi_h, model_w, model_h);
    let dilated_mask = box_blur(&raw_resized_mask, model_w, model_h, 2);
    let binary_mask: Vec<f32> = raw_resized_mask
        .iter()
        .zip(dilated_mask.iter())
        .map(|(&m, &d)| if m >= 0.45 || d >= 0.15 { 1.0 } else { 0.0 })
        .collect();
    let mask_lat = resize_mask_f32_bilinear(&binary_mask, model_w, model_h, lat_w, lat_h)
        .into_iter()
        .map(|v| if v >= 0.35 { 1.0f32 } else { 0.0f32 })
        .collect::<Vec<_>>();

    let hw = model_w * model_h;
    let mut masked_img_nchw = vec![0.0f32; 3 * hw];
    for i in 0..hw {
        let keep = 1.0 - binary_mask[i];
        let px = resized_rgb[i];
        masked_img_nchw[i] = (px[0] * 2.0 - 1.0) * keep;
        masked_img_nchw[hw + i] = (px[1] * 2.0 - 1.0) * keep;
        masked_img_nchw[2 * hw + i] = (px[2] * 2.0 - 1.0) * keep;
    }

    let vae_enc_in_name = pack
        .vae_encoder
        .inputs()
        .first()
        .map(|i| i.name().to_owned())
        .unwrap_or_else(|| "sample".to_owned());
    let vae_enc_dtype = pack
        .vae_encoder
        .inputs()
        .first()
        .ok_or_else(|| AiError::Inference("VAE encoder has no inputs".to_owned()))?
        .dtype()
        .clone();
    let vae_enc_tensor = create_typed_tensor(
        &vae_enc_dtype,
        vec![1, 3, model_h, model_w],
        masked_img_nchw,
    )?;
    let vae_enc_out = pack
        .vae_encoder
        .run(vec![(vae_enc_in_name, vae_enc_tensor)])
        .map_err(|e| AiError::Inference(format!("VAE encoder failed: {e}")))?;
    if vae_enc_out.len() == 0 {
        return Err(AiError::Inference(
            "VAE encoder produced no outputs".to_owned(),
        ));
    }
    let (lat_shape, raw_masked_latents) = extract_tensor_as_f32(&vae_enc_out[0])?;
    drop(vae_enc_out);

    let required_lat =
        validate_vae_encoder_tensor(&lat_shape, raw_masked_latents.len(), lat_h, lat_w)?;
    let masked_latents: Vec<f32> = raw_masked_latents[..required_lat]
        .iter()
        .map(|&v| v * VAE_SCALE)
        .collect();
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    // 3. Denoise all variations with DDIM + CFG on cached 9-channel UNet.
    let provider_label = pack.provider_label.clone();
    let unet_inputs_meta: Vec<(String, ort::value::ValueType)> = pack
        .unet
        .inputs()
        .iter()
        .map(|i| (i.name().to_owned(), i.dtype().clone()))
        .collect();

    let mut scheduler = DpmPlusPlus2MKarrasScheduler::new(steps);
    let timesteps_snapshot: Vec<f32> = scheduler.timesteps().to_vec();
    let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_variations);

    for var_idx in 0..num_variations {
        scheduler.reset();
        let seed = base_seed.wrapping_add(var_idx as u64);
        let mut latents = sample_standard_normal(4 * lat_hw, seed);

        for (step_idx, &timestep) in timesteps_snapshot.iter().enumerate() {
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }
            on_progress(GenerativeFillProgress {
                variation_index: var_idx + 1,
                variation_count: num_variations,
                step: (step_idx + 1) as u32,
                total_steps: steps,
                stage: format!(
                    "Variation {}/{} · Step {}/{}",
                    var_idx + 1,
                    num_variations,
                    step_idx + 1,
                    steps
                ),
            });

            let mut sample_in = Vec::with_capacity(2 * 9 * lat_hw);
            for _ in 0..2 {
                sample_in.extend_from_slice(&latents);
                sample_in.extend_from_slice(&mask_lat);
                sample_in.extend_from_slice(&masked_latents);
            }

            let mut run_inputs = Vec::with_capacity(unet_inputs_meta.len());
            for (name, dtype) in &unet_inputs_meta {
                let lower = name.to_ascii_lowercase();
                let tensor = if lower.contains("timestep") {
                    let shape = match dtype {
                        ort::value::ValueType::Tensor { shape, .. } if shape.is_empty() => {
                            Vec::new()
                        }
                        ort::value::ValueType::Tensor { shape, .. }
                            if shape.len() == 1 && shape[0] == 2 =>
                        {
                            vec![2]
                        }
                        _ => vec![1],
                    };
                    let len = if shape.is_empty() { 1 } else { shape[0] };
                    create_typed_tensor(dtype, shape, vec![timestep; len])?
                } else if lower.contains("encoder") || lower.contains("hidden") {
                    create_typed_tensor(
                        dtype,
                        vec![2, CLIP_MAX_TOKENS, embed_dim],
                        text_embeds.clone(),
                    )?
                } else {
                    create_typed_tensor(dtype, vec![2, 9, lat_h, lat_w], sample_in.clone())?
                };
                run_inputs.push((name.clone(), tensor));
            }

            let outputs = pack
                .unet
                .run(run_inputs)
                .map_err(|e| AiError::Inference(format!("UNet step {step_idx} failed: {e}")))?;
            if outputs.len() == 0 {
                return Err(AiError::Inference("UNet produced no outputs".to_owned()));
            }
            let (pred_shape, pred_all) = extract_tensor_as_f32(&outputs[0])?;
            drop(outputs);

            let single_len = validate_unet_tensor(&pred_shape, pred_all.len(), lat_h, lat_w)?;
            let uncond = &pred_all[..single_len];
            let cond = &pred_all[single_len..2 * single_len];
            let mut guided = vec![0.0f32; single_len];
            for i in 0..single_len {
                guided[i] = uncond[i] + guidance_scale * (cond[i] - uncond[i]);
            }

            scheduler.step(&mut latents, &guided, step_idx);
        }

        denoised_latents.push((seed, latents));
    }

    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    // 4. Decode all variations back to RGB ROI with cached VAE decoder.
    on_progress(GenerativeFillProgress {
        variation_index: num_variations,
        variation_count: num_variations,
        step: steps,
        total_steps: steps,
        stage: "Decoding pixels (VAE)...".to_owned(),
    });
    let vae_dec_in_name = pack
        .vae_decoder
        .inputs()
        .first()
        .map(|i| i.name().to_owned())
        .unwrap_or_else(|| "latent_sample".to_owned());
    let vae_dec_dtype = pack
        .vae_decoder
        .inputs()
        .first()
        .ok_or_else(|| AiError::Inference("VAE decoder has no inputs".to_owned()))?
        .dtype()
        .clone();

    let mut roi_results = Vec::with_capacity(denoised_latents.len());
    for (seed, latents) in denoised_latents {
        let scaled: Vec<f32> = latents.iter().map(|&v| v / VAE_SCALE).collect();
        let dec_tensor = create_typed_tensor(&vae_dec_dtype, vec![1, 4, lat_h, lat_w], scaled)?;
        let dec_out = pack
            .vae_decoder
            .run(vec![(vae_dec_in_name.clone(), dec_tensor)])
            .map_err(|e| AiError::Inference(format!("VAE decoder failed: {e}")))?;
        if dec_out.len() == 0 {
            return Err(AiError::Inference(
                "VAE decoder produced no outputs".to_owned(),
            ));
        }
        let (img_shape, img_nchw) = extract_tensor_as_f32(&dec_out[0])?;
        drop(dec_out);

        let dec_hw = validate_vae_decoder_tensor(&img_shape, img_nchw.len(), model_h, model_w)?;
        let mut model_rgb = vec![[0.0f32; 3]; dec_hw];
        for i in 0..dec_hw {
            model_rgb[i] = [
                (img_nchw[i] * 0.5 + 0.5).clamp(0.0, 1.0),
                (img_nchw[dec_hw + i] * 0.5 + 0.5).clamp(0.0, 1.0),
                (img_nchw[2 * dec_hw + i] * 0.5 + 0.5).clamp(0.0, 1.0),
            ];
        }
        let filled_roi = resize_rgb_bicubic(&model_rgb, model_w, model_h, roi_w, roi_h);
        roi_results.push((seed, filled_roi));
    }

    let label = format!("ONNX {model_name} • {provider_label}");
    Ok((roi_results, label))
}
