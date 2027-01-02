use crate::MAX_LOCAL_MASKS;
use egui_wgpu::wgpu;
use rawr_platform::{DisplayBitDepth, GpuBackendPreference};
use thiserror::Error;

/// Maximum long-edge dimension (in pixels) for the GPU-downsampled interactive viewport proxy.
pub const AUTO_PROXY_MAX_DIM: u32 = 2560;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no compatible GPU adapter found")]
    NoAdapter,
    #[error("failed to request GPU device: {0}")]
    DeviceRequest(String),
    #[error("shader hot-reload error: {0}")]
    ShaderReload(String),
    #[error(
        "full-resolution render of {width}x{height} exceeds GPU max_texture_dimension_2d ({max_dim}); refusing to silently crop"
    )]
    UnsupportedDimensions {
        width: u32,
        height: u32,
        max_dim: u32,
    },
    #[error(
        "invalid decoded pixel buffer for {width}x{height}: expected at least {expected} samples, got {actual}"
    )]
    InvalidPixelBuffer {
        width: u32,
        height: u32,
        expected: usize,
        actual: usize,
    },
    #[error("invalid Compose pixel layer '{layer}' ({width}x{height}, {actual} RGBA bytes)")]
    InvalidComposePixels {
        layer: String,
        width: u32,
        height: u32,
        actual: usize,
    },
    #[error("failed to load {kind} '{path}': {detail}")]
    ColorTransformLoad {
        kind: &'static str,
        path: String,
        detail: String,
    },
    #[error("GPU readback failed")]
    ReadbackFailed,
    #[error(
        "Develop mask '{0}' is missing or stale. Restore it, refresh it or detach its Compose link before exporting."
    )]
    InvalidMaskLink(String),
}

/// Converts [`GpuBackendPreference`] into `wgpu::Backends` flags.
pub fn wgpu_backends_for_pref(pref: GpuBackendPreference) -> wgpu::Backends {
    match pref {
        GpuBackendPreference::Auto => wgpu::Backends::PRIMARY | wgpu::Backends::GL,
        GpuBackendPreference::Dx12 => wgpu::Backends::DX12,
        GpuBackendPreference::Metal => wgpu::Backends::METAL,
        GpuBackendPreference::Vulkan => wgpu::Backends::VULKAN,
        GpuBackendPreference::Gl => wgpu::Backends::GL,
    }
}

/// Selects the best supported swapchain texture format for a requested [`DisplayBitDepth`].
pub fn preferred_surface_format(
    supported: &[wgpu::TextureFormat],
    pref: DisplayBitDepth,
) -> Option<wgpu::TextureFormat> {
    let pick_srgb_8bit = || {
        supported
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| supported.first().copied())
    };
    match pref {
        DisplayBitDepth::HdrScRgb => supported
            .iter()
            .copied()
            .find(|&f| f == wgpu::TextureFormat::Rgba16Float)
            .or_else(|| {
                supported
                    .iter()
                    .copied()
                    .find(|&f| f == wgpu::TextureFormat::Rgb10a2Unorm)
            })
            .or_else(pick_srgb_8bit),
        DisplayBitDepth::WideGamut10Bit => supported
            .iter()
            .copied()
            .find(|&f| f == wgpu::TextureFormat::Rgb10a2Unorm)
            .or_else(|| {
                supported
                    .iter()
                    .copied()
                    .find(|&f| f == wgpu::TextureFormat::Rgba16Float)
            })
            .or_else(pick_srgb_8bit),
        DisplayBitDepth::Sdr8Bit => pick_srgb_8bit(),
    }
}

/// Returns `true` when `format` is an HDR / wide-gamut swapchain format (`Rgba16Float` or `Rgb10a2Unorm`).
pub fn is_hdr_surface_format(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgb10a2Unorm
    )
}

pub(crate) fn surface_mode_for_format(format: wgpu::TextureFormat) -> u32 {
    if format == wgpu::TextureFormat::Rgba16Float {
        2
    } else if format.is_srgb() {
        1
    } else {
        0
    }
}

/// Before/After comparison mode for the zero-copy viewport shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompareMode {
    #[default]
    After,
    Before,
    Split,
}

impl CompareMode {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::After => 0,
            Self::Before => 1,
            Self::Split => 2,
        }
    }
}

/// Controls whether large photos use a GPU-downsampled working texture during interactive editing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewportProxyMode {
    /// Uses a GPU-downsampled `<= 2560px` working texture when Fit-to-Screen on large photos
    /// (> 2560px), reducing resident VRAM by ~80-95% and accelerating live sliders 4-10x,
    /// while promoting seamlessly to full native resolution on 1:1 zoom and Export.
    #[default]
    AutoProxy,
    /// Always keeps the full native sensor resolution resident in VRAM during interactive editing.
    AlwaysFullRes,
}

/// Interactive diagnostic & mask visualization overlays rendered in `develop.wgsl`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OverlayOptions {
    pub show_clipping: bool,
    pub focus_peaking: bool,
    pub visualize_spots: bool,
    pub selected_mask_overlay: Option<usize>,
    /// Solid sRGB proofing background for the isolated mask.
    pub mask_backdrop: Option<[u8; 3]>,
    /// Private render pass for reading the exact evaluated mask in the alpha channel.
    pub capture_mask: bool,
    pub show_hdr_visualization: bool,
}

impl OverlayOptions {
    pub(crate) fn flags_u32(self, bw_enabled: bool) -> u32 {
        let mut f = 0u32;
        if self.show_clipping {
            f |= 1;
        }
        if self.focus_peaking {
            f |= 2;
        }
        if self.visualize_spots {
            f |= 4;
        }
        if bw_enabled {
            f |= 8;
        }
        if self.show_hdr_visualization {
            f |= 32;
        }
        if self.capture_mask {
            f |= 128;
        } else if self.mask_backdrop.is_some()
            && self
                .selected_mask_overlay
                .is_some_and(|idx| idx < MAX_LOCAL_MASKS)
        {
            f |= 64;
        }
        f
    }

    pub(crate) fn selected_mask_u32(self) -> u32 {
        match self.selected_mask_overlay {
            Some(idx) if idx < MAX_LOCAL_MASKS => {
                let [r, g, b] = self.mask_backdrop.unwrap_or_default();
                u32::from_le_bytes([idx as u8, r, g, b])
            }
            _ => 99,
        }
    }
}

/// GPU-computed 256-bin RGB + Luminance + 64-bin HDR headroom histogram ready for UI rendering.
#[derive(Debug, Clone)]
pub struct GpuHistogram {
    pub r: [u32; 256],
    pub g: [u32; 256],
    pub b: [u32; 256],
    pub luma: [u32; 256],
    /// 64 HDR headroom bins covering `log2(max(R, G, B))` in `(0.0, 4.0]` stops above SDR `1.0`.
    pub hdr_bins: [u32; 64],
    pub total_pixels: u64,
    /// Peak bin count across interior bins `[2..254]` so clipping spikes don't crush the curve.
    pub scale_peak: u32,
    pub highlight_clip_pct: f32,
    pub shadow_clip_pct: f32,
}

impl Default for GpuHistogram {
    fn default() -> Self {
        Self {
            r: [0; 256],
            g: [0; 256],
            b: [0; 256],
            luma: [0; 256],
            hdr_bins: [0; 64],
            total_pixels: 0,
            scale_peak: 1,
            highlight_clip_pct: 0.0,
            shadow_clip_pct: 0.0,
        }
    }
}

impl GpuHistogram {
    pub fn from_raw_bins(bins: &[u32; 1088], total_pixels: u64) -> Self {
        let mut r = [0u32; 256];
        let mut g = [0u32; 256];
        let mut b = [0u32; 256];
        let mut luma = [0u32; 256];
        let mut hdr_bins = [0u32; 64];
        r.copy_from_slice(&bins[0..256]);
        g.copy_from_slice(&bins[256..512]);
        b.copy_from_slice(&bins[512..768]);
        luma.copy_from_slice(&bins[768..1024]);
        hdr_bins.copy_from_slice(&bins[1024..1088]);

        let mut peak = 1u32;
        for i in 2..254 {
            peak = peak.max(r[i]).max(g[i]).max(b[i]).max(luma[i]);
        }
        if peak <= 1 {
            for i in 0..256 {
                peak = peak.max(r[i]).max(g[i]).max(b[i]).max(luma[i]);
            }
        }

        let denom = total_pixels.max(1) as f32;
        let hi_clip = r[255].max(g[255]).max(b[255]) as f32 / denom * 100.0;
        let lo_clip = luma[0] as f32 / denom * 100.0;

        Self {
            r,
            g,
            b,
            luma,
            hdr_bins,
            total_pixels,
            scale_peak: peak.max(1),
            highlight_clip_pct: hi_clip,
            shadow_clip_pct: lo_clip,
        }
    }
}
