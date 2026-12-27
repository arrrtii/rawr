//! Hardware execution provider selection (CUDA, TensorRT-RTX, DirectML, WebGPU, CoreML, CPU)
//! and ONNX session builders.

use super::get_ort_env;
#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
))]
use super::{collect_webgpu_force_cpu_nodes, sanitize_onnx_for_webgpu};
use crate::models::{AiError, AiExecutionProvider};
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel, SessionBuilder};
use std::path::Path;

/// Returns the bounded multi-threaded CPU intra-op thread count used across sessions
/// so residual CPU nodes and CPU fallback never stall on a single core.
fn default_cpu_intra_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4)
}

#[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
fn coreml_cache_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("rawr_coreml_cache");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Returns `true` when `provider` supports 512px+ restoration tiles efficiently on GPU.
pub(super) fn provider_supports_large_tiles(provider: AiExecutionProvider) -> bool {
    provider.is_nvidia_gpu()
        || (cfg!(target_os = "macos") && provider == AiExecutionProvider::WebGpu)
}

pub(super) enum ModelSource<'a> {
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
                owned_bytes = std::fs::read(path).ok();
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
pub(crate) fn build_session_from_file(
    path: &Path,
) -> Result<(Session, AiExecutionProvider), AiError> {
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
                tracing::warn!(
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
                tracing::warn!(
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
                tracing::warn!(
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
                tracing::info!(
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
                tracing::warn!(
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
                tracing::warn!(
                    "CoreML GPU execution provider unavailable for {source_label} ({err}); falling back to CPU"
                );
            }
        }
    }

    build_cpu_session(source_label, source)
}

pub(super) fn build_cpu_session(
    source_label: &str,
    source: ModelSource<'_>,
) -> Result<(Session, AiExecutionProvider), AiError> {
    let env = get_ort_env()?;
    let cpu_threads = default_cpu_intra_threads();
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
