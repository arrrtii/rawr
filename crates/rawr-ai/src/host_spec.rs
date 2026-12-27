//! Cross-platform host GPU VRAM and system RAM detection for automatic Generative Fill
//! model selection and memory/resolution tuning.
//!
//! Uses only safe OS probes (no `unsafe` FFI) and caches the result process-wide in a
//! [`OnceLock`] so UI frames and inference calls pay zero repeated probe overhead.

use crate::models::GenerativeFillModelId;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Detected host memory and GPU capabilities used to choose default AI settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostHardwareSpec {
    /// Detected GPU model name when available (e.g. `"NVIDIA GeForce RTX 5070 Ti"`).
    pub gpu_name: Option<String>,
    /// Dedicated GPU VRAM in MiB (or usable GPU share of unified memory on Apple Silicon).
    pub gpu_vram_mb: Option<u64>,
    /// Total system RAM in MiB.
    pub total_ram_mb: Option<u64>,
    /// `true` on unified-memory platforms (e.g. Apple Silicon macOS).
    pub unified_memory: bool,
}

/// Automatically selected Generative Fill execution profile matched to [`HostHardwareSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerativeFillAutoProfile {
    /// Best model pack for this host when choosing automatically.
    pub recommended_model: GenerativeFillModelId,
    /// Whether the optional HQ (`FLUX.1 Fill Q4 GGUF`) pack can run comfortably on this host.
    pub hq_supported: bool,
    /// Recommended max ROI resolution edge for ONNX (`512` or `640`).
    pub onnx_max_edge: usize,
    /// Recommended max ROI resolution edge for HQ FLUX.1 Fill (`768` or `1024`).
    pub hq_max_edge: usize,
    /// Pass `--offload-to-cpu` to `stable-diffusion.cpp` to fit in 6-12 GB VRAM.
    pub hq_offload_to_cpu: bool,
    /// Pass `--vae-tiling` to `stable-diffusion.cpp` (saves ~2.4 GB peak VRAM at 1024px).
    pub hq_vae_tiling: bool,
    /// Recommended default variation count (`1..=3`).
    pub default_variations: usize,
    /// Recommended default denoising steps (`16..=20`).
    pub default_steps: u32,
    /// Concise human-readable summary for UI badges/tooltips.
    pub summary: String,
}

static CACHED_HOST_SPEC: OnceLock<HostHardwareSpec> = OnceLock::new();

impl HostHardwareSpec {
    /// Detects and caches the current machine's GPU VRAM and system RAM.
    pub fn detect() -> &'static Self {
        CACHED_HOST_SPEC.get_or_init(Self::probe_uncached)
    }

    /// Computes the recommended Generative Fill model and runtime settings for this host.
    pub fn generative_fill_profile(&self) -> GenerativeFillAutoProfile {
        let vram_mb = self.gpu_vram_mb.unwrap_or(0);
        let ram_mb = self.total_ram_mb.unwrap_or(0);

        // Effective GPU memory budget: on unified memory (Apple Silicon), use detected GPU share
        // or 75% of total RAM if GPU share wasn't reported explicitly.
        let effective_vram_mb = if self.unified_memory && vram_mb == 0 {
            (ram_mb * 3) / 4
        } else {
            vram_mb
        };

        let gpu_prefix = match (&self.gpu_name, effective_vram_mb) {
            (Some(name), mb) if mb >= 1024 => {
                format!("{name} ({:.0} GB)", mb as f64 / 1024.0)
            }
            (None, mb) if mb >= 1024 => {
                if self.unified_memory {
                    format!("Unified Memory ({:.0} GB GPU)", mb as f64 / 1024.0)
                } else {
                    format!("{:.0} GB VRAM", mb as f64 / 1024.0)
                }
            }
            (Some(name), _) => name.clone(),
            (None, _) => "Standard GPU/CPU".to_owned(),
        };

        // Tier 1: High VRAM (>= 14 GB discrete VRAM, or >= 24 GB Apple Silicon unified)
        // Full-speed 1024px FLUX.1 Fill HQ directly on GPU + 640px ONNX.
        if (!self.unified_memory && effective_vram_mb >= 14_000)
            || (self.unified_memory && ram_mb >= 24_000)
        {
            return GenerativeFillAutoProfile {
                recommended_model: GenerativeFillModelId::SdCppFlux1FillQ4,
                hq_supported: true,
                onnx_max_edge: 640,
                hq_max_edge: 1024,
                hq_offload_to_cpu: false,
                hq_vae_tiling: true,
                default_variations: 3,
                default_steps: 20,
                summary: format!("{gpu_prefix} · HQ FLUX & ONNX full-speed"),
            };
        }

        // Tier 2: Mid VRAM (10-13.9 GB discrete VRAM, or 16-23.9 GB unified)
        // ONNX 640px is fast default; HQ FLUX runs cleanly at 1024px with CPU weight offload.
        if (!self.unified_memory && effective_vram_mb >= 10_000)
            || (self.unified_memory && ram_mb >= 16_000)
        {
            return GenerativeFillAutoProfile {
                recommended_model: GenerativeFillModelId::OnnxRealisticVisionV51,
                hq_supported: true,
                onnx_max_edge: 640,
                hq_max_edge: 1024,
                hq_offload_to_cpu: true,
                hq_vae_tiling: true,
                default_variations: 3,
                default_steps: 20,
                summary: format!("{gpu_prefix} · ONNX fast, HQ uses CPU offload"),
            };
        }

        // Tier 3: Compact VRAM (6-9.9 GB VRAM + >= 15 GB RAM)
        // ONNX 512px default; HQ FLUX still possible in 768px low-VRAM offload mode.
        if effective_vram_mb >= 5_800 && (ram_mb == 0 || ram_mb >= 15_000) {
            return GenerativeFillAutoProfile {
                recommended_model: GenerativeFillModelId::OnnxRealisticVisionV51,
                hq_supported: true,
                onnx_max_edge: 512,
                hq_max_edge: 768,
                hq_offload_to_cpu: true,
                hq_vae_tiling: true,
                default_variations: 2,
                default_steps: 20,
                summary: format!("{gpu_prefix} · ONNX recommended (HQ low-VRAM 768px)"),
            };
        }

        // Tier 4: Entry / Integrated (< 6 GB VRAM or unknown)
        GenerativeFillAutoProfile {
            recommended_model: GenerativeFillModelId::OnnxRealisticVisionV51,
            hq_supported: false,
            onnx_max_edge: 512,
            hq_max_edge: 768,
            hq_offload_to_cpu: true,
            hq_vae_tiling: true,
            default_variations: 1,
            default_steps: 16,
            summary: format!("{gpu_prefix} · ONNX compact mode (HQ needs 8+ GB VRAM)"),
        }
    }

    fn probe_uncached() -> Self {
        #[cfg(target_os = "windows")]
        {
            probe_windows()
        }
        #[cfg(target_os = "macos")]
        {
            probe_macos()
        }
        #[cfg(target_os = "linux")]
        {
            probe_linux()
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
        {
            Self {
                gpu_name: None,
                gpu_vram_mb: None,
                total_ram_mb: None,
                unified_memory: false,
            }
        }
    }
}

#[cfg(any(target_os = "windows", target_os = "macos", target_os = "linux"))]
fn silent_cmd(program: &str) -> std::process::Command {
    let mut cmd = std::process::Command::new(program);
    cmd.stdin(std::process::Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Parses `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` output,
/// selecting the GPU with the largest VRAM when multiple GPUs are present.
#[cfg(any(target_os = "windows", target_os = "linux", test))]
fn parse_nvidia_smi_csv(stdout: &str) -> Option<(String, u64)> {
    let mut best: Option<(String, u64)> = None;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((name, mem_str)) = trimmed.rsplit_once(',') else {
            continue;
        };
        if let Ok(mb) = mem_str.trim().parse::<u64>()
            && mb > 0
            && best.as_ref().is_none_or(|(_, prev)| mb > *prev)
        {
            best = Some((name.trim().to_owned(), mb));
        }
    }
    best
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn query_nvidia_smi() -> Option<(String, u64)> {
    let out = silent_cmd("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    parse_nvidia_smi_csv(&text)
}

#[cfg(target_os = "windows")]
fn probe_windows() -> HostHardwareSpec {
    let mut gpu = query_nvidia_smi();
    let mut total_ram_mb = None;

    // Single lightweight PowerShell query for total RAM and (if not NVIDIA) exact 64-bit
    // registry `HardwareInformation.qwMemorySize` (avoids WMI's 4 GB uint32 AdapterRAM cap).
    let ps_script = if gpu.is_some() {
        "$cs = Get-CimInstance Win32_ComputerSystem; if ($cs) { [math]::Floor($cs.TotalPhysicalMemory / 1MB) }"
    } else {
        "$ram = [math]::Floor((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1MB); \
         $bestName = ''; $bestMb = 0; \
         Get-ItemProperty 'HKLM:\\SYSTEM\\ControlSet001\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | ForEach-Object { \
           $qw = $_.'HardwareInformation.qwMemorySize'; \
           if ($qw -is [int64] -or $qw -is [uint64]) { \
             $mb = [math]::Floor($qw / 1MB); \
             if ($mb -gt $bestMb) { $bestMb = $mb; $bestName = $_.DriverDesc } \
           } \
         }; \
         Write-Output \"RAM=$ram\"; Write-Output \"GPU=$bestName|$bestMb\""
    };

    if let Ok(out) = silent_cmd("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", ps_script])
        .output()
        && out.status.success()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("RAM=") {
                total_ram_mb = rest.trim().parse::<u64>().ok();
            } else if let Some(rest) = line.strip_prefix("GPU=") {
                if let Some((name, mb_str)) = rest.rsplit_once('|')
                    && let Ok(mb) = mb_str.trim().parse::<u64>()
                    && mb > 0
                {
                    let name_opt = name.trim();
                    gpu = Some((
                        if name_opt.is_empty() {
                            "Discrete GPU".to_owned()
                        } else {
                            name_opt.to_owned()
                        },
                        mb,
                    ));
                }
            } else if total_ram_mb.is_none()
                && let Ok(mb) = line.parse::<u64>()
                && mb > 512
            {
                total_ram_mb = Some(mb);
            }
        }
    }

    HostHardwareSpec {
        gpu_name: gpu.as_ref().map(|(n, _)| n.clone()),
        gpu_vram_mb: gpu.map(|(_, mb)| mb),
        total_ram_mb,
        unified_memory: false,
    }
}

#[cfg(target_os = "macos")]
fn probe_macos() -> HostHardwareSpec {
    let total_ram_mb = silent_cmd("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .parse::<u64>()
                .ok()
        })
        .map(|bytes| bytes / (1024 * 1024));

    let unified_memory = cfg!(target_arch = "aarch64");
    let gpu_vram_mb = if unified_memory {
        total_ram_mb.map(|ram| (ram * 3) / 4)
    } else {
        None
    };
    let gpu_name = if unified_memory {
        Some("Apple Silicon GPU".to_owned())
    } else {
        None
    };

    HostHardwareSpec {
        gpu_name,
        gpu_vram_mb,
        total_ram_mb,
        unified_memory,
    }
}

#[cfg(target_os = "linux")]
fn probe_linux() -> HostHardwareSpec {
    let total_ram_mb = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|txt| {
            txt.lines().find_map(|line| {
                let rest = line.strip_prefix("MemTotal:")?.trim();
                let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                Some(kb / 1024)
            })
        });

    let mut gpu = query_nvidia_smi();
    if gpu.is_none()
        && let Ok(entries) = std::fs::read_dir("/sys/class/drm")
    {
        let mut best_mb = 0u64;
        for entry in entries.flatten() {
            let vram_path = entry.path().join("device/mem_info_vram_total");
            if let Ok(raw) = std::fs::read_to_string(vram_path)
                && let Ok(bytes) = raw.trim().parse::<u64>()
            {
                let mb = bytes / (1024 * 1024);
                if mb > best_mb {
                    best_mb = mb;
                }
            }
        }
        if best_mb > 0 {
            gpu = Some(("Vulkan GPU".to_owned(), best_mb));
        }
    }

    HostHardwareSpec {
        gpu_name: gpu.as_ref().map(|(n, _)| n.clone()),
        gpu_vram_mb: gpu.map(|(_, mb)| mb),
        total_ram_mb,
        unified_memory: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_and_picks_largest_gpu() {
        let csv = "NVIDIA GeForce GTX 1050, 4096\nNVIDIA GeForce RTX 5070 Ti, 16303\n";
        let (name, mb) = parse_nvidia_smi_csv(csv).unwrap();
        assert_eq!(name, "NVIDIA GeForce RTX 5070 Ti");
        assert_eq!(mb, 16303);
    }

    #[test]
    fn auto_profile_adapts_across_vram_tiers() {
        let high = HostHardwareSpec {
            gpu_name: Some("RTX 5070 Ti".to_owned()),
            gpu_vram_mb: Some(16303),
            total_ram_mb: Some(32768),
            unified_memory: false,
        }
        .generative_fill_profile();
        assert_eq!(
            high.recommended_model,
            GenerativeFillModelId::SdCppFlux1FillQ4
        );
        assert!(high.hq_supported);
        assert!(!high.hq_offload_to_cpu);
        assert!(high.hq_vae_tiling);
        assert_eq!(high.hq_max_edge, 1024);
        assert_eq!(high.onnx_max_edge, 640);

        let mid_12gb = HostHardwareSpec {
            gpu_name: Some("RTX 4070".to_owned()),
            gpu_vram_mb: Some(12288),
            total_ram_mb: Some(32768),
            unified_memory: false,
        }
        .generative_fill_profile();
        assert_eq!(
            mid_12gb.recommended_model,
            GenerativeFillModelId::OnnxRealisticVisionV51
        );
        assert!(mid_12gb.hq_supported);
        assert!(mid_12gb.hq_offload_to_cpu);
        assert_eq!(mid_12gb.hq_max_edge, 1024);

        let compact_8gb = HostHardwareSpec {
            gpu_name: Some("RTX 4060".to_owned()),
            gpu_vram_mb: Some(8192),
            total_ram_mb: Some(16384),
            unified_memory: false,
        }
        .generative_fill_profile();
        assert_eq!(
            compact_8gb.recommended_model,
            GenerativeFillModelId::OnnxRealisticVisionV51
        );
        assert!(compact_8gb.hq_supported);
        assert!(compact_8gb.hq_offload_to_cpu);
        assert_eq!(compact_8gb.hq_max_edge, 768);
        assert_eq!(compact_8gb.onnx_max_edge, 512);
        assert_eq!(compact_8gb.default_variations, 2);

        let entry_4gb = HostHardwareSpec {
            gpu_name: Some("Integrated".to_owned()),
            gpu_vram_mb: Some(4096),
            total_ram_mb: Some(16384),
            unified_memory: false,
        }
        .generative_fill_profile();
        assert!(!entry_4gb.hq_supported);
        assert_eq!(entry_4gb.default_variations, 1);
        assert_eq!(entry_4gb.default_steps, 16);

        let mac_32gb = HostHardwareSpec {
            gpu_name: Some("Apple Silicon GPU".to_owned()),
            gpu_vram_mb: Some(24576),
            total_ram_mb: Some(32768),
            unified_memory: true,
        }
        .generative_fill_profile();
        assert_eq!(
            mac_32gb.recommended_model,
            GenerativeFillModelId::SdCppFlux1FillQ4
        );
        assert!(!mac_32gb.hq_offload_to_cpu);
    }

    #[test]
    fn live_host_detection_reports_profile_cleanly() {
        let spec = HostHardwareSpec::detect();
        let profile = spec.generative_fill_profile();
        println!("Detected host spec: {spec:?}");
        println!("Auto profile: {profile:?}");
        assert!(!profile.summary.is_empty());
        assert!(profile.onnx_max_edge >= 512);
        assert!(profile.hq_max_edge >= 768);
        assert!(profile.default_variations >= 1);
    }
}
