//! Cross-platform GPU image-processing engine for `rawr` built on `wgpu` + WGSL.
//!
//! Architecture (Phases 2, 3 & 4):
//! 1. **Stage A (`demosaic.wgsl`)**: Raw CFA mosaic (`R16Uint`) or linear RGB
//!    (`Rgba16Float`) is uploaded once and demosaiced (Bayer RCD / X-Trans directional +
//!    hot-pixel suppression + Inpaint Opposed highlight reconstruction) into a cached
//!    `Rgba16Float` **Linear Rec.2020 (D65)** texture (`base_tex`). Optional DCP camera
//!    matrices override `cam_to_rec2020` cleanly.
//! 2. **Stage A5 (`optics_denoise.wgsl`)**: Cached dirty-checked pass producing
//!    `pre_tex` (`Rgba16Float`). Applies Lensfun distortion/vignette/TCA/defringe,
//!    crop/straighten/Upright homography, dynamic non-destructive spot heal/clone
//!    patches, and edge-preserving joint bilateral Luma+Chroma denoise via a 20x20
//!    workgroup shared-memory tile.
//! 3. **Stage A6 (`pyramid.wgsl`)**: Two separable compute passes (`pass_dir = 0` ->
//!    transient `pyramid_tmp_tex`, `pass_dir = 1` -> `detail_tex`) computing edge-aware
//!    multi-scale log-luminance bands + dark-channel veil whenever `pre_tex` updates.
//!    The intermediate texture is allocated transiently only during Stage A6 and dropped
//!    immediately after submission to save VRAM.
//! 4. **Stage B (`develop.wgsl` + `histogram.wgsl`)**: Runs on every interactive edit
//!    entirely on GPU-resident VRAM textures (<2 ms on desktop GPUs). Applies calibration,
//!    WB, exposure, halo-free multi-scale tone/presence, up to 16 unified local masks,
//!    OKLab/OKLCH HSL/Vibrance/Saturation/3-Way Color Grading/B&W, AgX/Sigmoid/Neutral
//!    display transform, 256x1 Tone Curve LUT, optional `.cube` 3D LUT, edge-masked
//!    sharpening, vignette, grain, and diagnostic overlays.
//! 5. **Zero-Copy Viewport (`viewport.wgsl`)**: [`ViewportCallback`] implements
//!    [`egui_wgpu::CallbackTrait`] to draw `after_tex` / lazy `before_tex` directly inside
//!    `egui`'s render pass. Large photos (> [`AUTO_PROXY_MAX_DIM`]) can use an adaptive
//!    GPU-downsampled proxy after full-sensor demosaicing while keeping exports full-res.

pub mod compose;
pub use compose::*;

use bytemuck::{Pod, Zeroable};
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use rawr_color::{DcpProfile, Lut3D, Mat3, SoftProofLut};
use rawr_core::{
    CfaPattern, EditRecipe, GeometrySettings, LocalMask, OpticsSettings, PhotoMetadata, SpotPatch,
    SubMask, ToneCurveSettings,
};
use rawr_decode::{DecodedImage, DecodedPixels};
use rawr_optics::{
    LensDatabase, OPTICS_FIELD_H, OPTICS_FIELD_W, OpticsField, OpticsMatchInfo, OpticsQuery,
    OpticsResolution, geometry_inverse_homography,
};
use rawr_platform::{DisplayBitDepth, GpuBackendPreference};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use thiserror::Error;
use tracing::{info, warn};

pub use egui_wgpu::wgpu;

const EMBEDDED_DEMOSAIC_WGSL: &str = include_str!("../../../shaders/demosaic.wgsl");
const EMBEDDED_OPTICS_DENOISE_WGSL: &str = include_str!("../../../shaders/optics_denoise.wgsl");
const EMBEDDED_PYRAMID_WGSL: &str = include_str!("../../../shaders/pyramid.wgsl");
const EMBEDDED_DEVELOP_WGSL: &str = include_str!("../../../shaders/develop.wgsl");
const EMBEDDED_HISTOGRAM_WGSL: &str = include_str!("../../../shaders/histogram.wgsl");
const EMBEDDED_VIEWPORT_WGSL: &str = include_str!("../../../shaders/viewport.wgsl");

/// High-quality area/box-averaged linear HDR downsampler for Adaptive Viewport Proxy.
/// Preserves unbounded linear Rec.2020 values (> 1.0) with exact fractional pixel overlap.
const EMBEDDED_DOWNSAMPLE_WGSL: &str = r#"
struct DownsampleParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: DownsampleParams;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.dst_h) {
        return;
    }
    let scale_x = f32(params.src_w) / f32(params.dst_w);
    let scale_y = f32(params.src_h) / f32(params.dst_h);
    let sx0 = f32(gid.x) * scale_x;
    let sx1 = f32(gid.x + 1u) * scale_x;
    let sy0 = f32(gid.y) * scale_y;
    let sy1 = f32(gid.y + 1u) * scale_y;

    let ix0 = clamp(i32(floor(sx0)), 0, i32(params.src_w) - 1);
    let ix1 = clamp(max(i32(ceil(sx1)) - 1, ix0), 0, i32(params.src_w) - 1);
    let iy0 = clamp(i32(floor(sy0)), 0, i32(params.src_h) - 1);
    let iy1 = clamp(max(i32(ceil(sy1)) - 1, iy0), 0, i32(params.src_h) - 1);

    var acc = vec4<f32>(0.0);
    var w_sum = 0.0;
    for (var iy = iy0; iy <= iy1; iy = iy + 1) {
        let wy = max(min(f32(iy + 1), sy1) - max(f32(iy), sy0), 0.0);
        for (var ix = ix0; ix <= ix1; ix = ix + 1) {
            let wx = max(min(f32(ix + 1), sx1) - max(f32(ix), sx0), 0.0);
            let w = wx * wy;
            acc += textureLoad(src_tex, vec2<i32>(ix, iy), 0) * w;
            w_sum += w;
        }
    }
    let out_val = acc / max(w_sum, 1e-6);
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), out_val);
}
"#;

/// Maximum long-edge dimension (in pixels) for the GPU-downsampled interactive viewport proxy.
pub const AUTO_PROXY_MAX_DIM: u32 = 2560;

const INITIAL_SPOTS_CAPACITY: usize = 32;
const MAX_LOCAL_MASKS: usize = 16;
const MAX_RASTER_MASK_LAYERS: u32 = 16;
const RASTER_MASK_DIM: u32 = 1024;
const INITIAL_SUBMASK_CAPACITY: usize = 256;
const MAX_POINT_COLORS: usize = 8;
const MAX_RED_EYES: usize = 16;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no compatible GPU adapter found")]
    NoAdapter,
    #[error("failed to request GPU device: {0}")]
    DeviceRequest(String),
    #[error("shader hot-reload error: {0}")]
    ShaderReload(String),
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

fn surface_mode_for_format(format: wgpu::TextureFormat) -> u32 {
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
    pub show_hdr_visualization: bool,
}

impl OverlayOptions {
    fn flags_u32(self, bw_enabled: bool) -> u32 {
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
        f
    }

    fn selected_mask_u32(self) -> u32 {
        match self.selected_mask_overlay {
            Some(idx) if idx < MAX_LOCAL_MASKS => idx as u32,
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DemosaicUniforms {
    width: u32,
    height: u32,
    mode: u32,
    cfa_width: u32,
    black_level: [f32; 4],
    white_level: [f32; 4],
    wb_coeffs: [f32; 4],
    cam_to_rec2020_r0: [f32; 4],
    cam_to_rec2020_r1: [f32; 4],
    cam_to_rec2020_r2: [f32; 4],
    cfa_packed: [[u32; 4]; 9],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpotGpu {
    target_source: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OpticsDenoiseUniforms {
    width: u32,
    height: u32,
    spot_count: u32,
    flags: u32,
    distortion_abcd: [f32; 4],
    vignette_k123: [f32; 4],
    tca_defringe: [f32; 4],
    denoise: [f32; 4],
    geom_r0: [f32; 4],
    geom_r1: [f32; 4],
    geom_r2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PyramidUniforms {
    width: u32,
    height: u32,
    pass_dir: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SubMaskGpu {
    header: [u32; 4],
    p0: [f32; 4],
    p1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskAdjustGpu {
    header: [u32; 4],
    adj0: [f32; 4],
    adj1: [f32; 4],
    adj2: [f32; 4],
    adj3: [f32; 4],
    adj4: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DevelopUniforms {
    dims: [u32; 4],
    mask_meta: [u32; 4],
    light0: [f32; 4],
    light1: [f32; 4],
    presence: [f32; 4],
    color0: [f32; 4],
    effects: [f32; 4],
    effects1: [f32; 4],
    hsl_h0: [f32; 4],
    hsl_h1: [f32; 4],
    hsl_s0: [f32; 4],
    hsl_s1: [f32; 4],
    hsl_l0: [f32; 4],
    hsl_l1: [f32; 4],
    bw_m0: [f32; 4],
    bw_m1: [f32; 4],
    grade_shadows: [f32; 4],
    grade_midtones: [f32; 4],
    grade_highlights: [f32; 4],
    calib0: [f32; 4],
    calib1: [f32; 4],
    extra_meta: [u32; 4],
    lens_blur0: [f32; 4],
    lens_blur1: [f32; 4],
    pc_src: [[f32; 4]; MAX_POINT_COLORS],
    pc_shift: [[f32; 4]; MAX_POINT_COLORS],
    red_eyes: [[f32; 4]; MAX_RED_EYES],
}

impl DevelopUniforms {
    #[allow(clippy::too_many_arguments)]
    fn from_recipe(
        width: u32,
        height: u32,
        recipe: &EditRecipe,
        overlays: OverlayOptions,
        mask_count: u32,
        submask_count: u32,
        has_lut3d: bool,
        has_depth_map: bool,
        has_custom_dcp: bool,
    ) -> Self {
        let g = &recipe.color_grading;
        let cal = &recipe.calibration;
        let eff = &recipe.effects;
        let det = &recipe.detail;
        let lb = &recipe.lens_blur;

        let pc_count = recipe.point_colors.len().min(MAX_POINT_COLORS);
        let mut pc_src = [[0.0f32; 4]; MAX_POINT_COLORS];
        let mut pc_shift = [[0.0f32; 4]; MAX_POINT_COLORS];
        let mut pc_viz_idx = 99u32;
        for (i, sw) in recipe.point_colors.iter().take(pc_count).enumerate() {
            pc_src[i] = [
                sw.src_hue_deg.rem_euclid(360.0).to_radians(),
                sw.src_sat.clamp(0.0, 1.0),
                sw.src_luma.clamp(0.0, 1.0),
                (sw.range * 0.01).clamp(0.05, 1.0),
            ];
            pc_shift[i] = [
                (sw.hue_shift * 0.01) * std::f32::consts::PI,
                (sw.sat_shift * 0.01).clamp(-1.0, 1.0),
                (sw.luma_shift * 0.01).clamp(-1.0, 1.0),
                if sw.enabled { 1.0 } else { 0.0 },
            ];
            if pc_viz_idx == 99 && sw.enabled && sw.visualize_range {
                pc_viz_idx = i as u32;
            }
        }

        let red_eye_count = recipe.red_eyes.len().min(MAX_RED_EYES);
        let mut red_eyes = [[0.0f32; 4]; MAX_RED_EYES];
        for (i, patch) in recipe.red_eyes.iter().take(red_eye_count).enumerate() {
            red_eyes[i] = [
                patch.center[0],
                patch.center[1],
                patch.radius.max(1e-4),
                (patch.pupil_darken * 0.01).clamp(0.0, 1.0),
            ];
        }

        let mut flags = overlays.flags_u32(recipe.bw.enabled);
        if has_custom_dcp {
            flags |= 16;
        }
        flags |= (recipe.camera_profile.as_u32() & 0xFF) << 8;

        Self {
            dims: [width, height, recipe.tone_mapper.as_u32(), flags],
            mask_meta: [
                mask_count,
                submask_count,
                overlays.selected_mask_u32(),
                u32::from(has_lut3d),
            ],
            light0: [
                2.0f32.powf(recipe.exposure),
                recipe.contrast,
                recipe.highlights,
                recipe.shadows,
            ],
            light1: [
                recipe.whites,
                recipe.blacks,
                recipe.temperature,
                recipe.tint,
            ],
            presence: [
                recipe.texture,
                recipe.clarity,
                recipe.dehaze,
                recipe.vibrance,
            ],
            color0: [
                recipe.saturation,
                (recipe.lut_strength * 0.01).clamp(0.0, 1.0),
                det.sharpen_amount,
                det.sharpen_masking,
            ],
            effects: [
                eff.vignette_amount,
                eff.vignette_midpoint,
                eff.vignette_feather,
                eff.grain_amount,
            ],
            effects1: [eff.grain_size, g.blending, g.balance, 0.0],
            hsl_h0: [
                recipe.hsl.hue[0],
                recipe.hsl.hue[1],
                recipe.hsl.hue[2],
                recipe.hsl.hue[3],
            ],
            hsl_h1: [
                recipe.hsl.hue[4],
                recipe.hsl.hue[5],
                recipe.hsl.hue[6],
                recipe.hsl.hue[7],
            ],
            hsl_s0: [
                recipe.hsl.saturation[0],
                recipe.hsl.saturation[1],
                recipe.hsl.saturation[2],
                recipe.hsl.saturation[3],
            ],
            hsl_s1: [
                recipe.hsl.saturation[4],
                recipe.hsl.saturation[5],
                recipe.hsl.saturation[6],
                recipe.hsl.saturation[7],
            ],
            hsl_l0: [
                recipe.hsl.luminance[0],
                recipe.hsl.luminance[1],
                recipe.hsl.luminance[2],
                recipe.hsl.luminance[3],
            ],
            hsl_l1: [
                recipe.hsl.luminance[4],
                recipe.hsl.luminance[5],
                recipe.hsl.luminance[6],
                recipe.hsl.luminance[7],
            ],
            bw_m0: [
                recipe.bw.mix[0],
                recipe.bw.mix[1],
                recipe.bw.mix[2],
                recipe.bw.mix[3],
            ],
            bw_m1: [
                recipe.bw.mix[4],
                recipe.bw.mix[5],
                recipe.bw.mix[6],
                recipe.bw.mix[7],
            ],
            grade_shadows: [
                g.shadows.hue_deg.to_radians(),
                g.shadows.saturation,
                g.shadows.luminance,
                0.0,
            ],
            grade_midtones: [
                g.midtones.hue_deg.to_radians(),
                g.midtones.saturation,
                g.midtones.luminance,
                0.0,
            ],
            grade_highlights: [
                g.highlights.hue_deg.to_radians(),
                g.highlights.saturation,
                g.highlights.luminance,
                0.0,
            ],
            calib0: [cal.red_hue, cal.red_sat, cal.green_hue, cal.green_sat],
            calib1: [cal.blue_hue, cal.blue_sat, cal.shadows_tint, 0.0],
            extra_meta: [
                pc_count as u32,
                pc_viz_idx,
                red_eye_count as u32,
                u32::from(recipe.hdr_edit),
            ],
            lens_blur0: [
                if lb.enabled { 1.0 } else { 0.0 },
                (lb.blur_amount * 0.01).clamp(0.0, 1.0),
                lb.focal_depth.clamp(0.0, 1.0),
                lb.focal_range.clamp(0.02, 0.95),
            ],
            lens_blur1: [
                (lb.bokeh_boost * 0.01).clamp(0.0, 1.0),
                f32::from(lb.blade_count.clamp(5, 9)),
                if lb.visualize_depth { 1.0 } else { 0.0 },
                if has_depth_map { 1.0 } else { 0.0 },
            ],
            pc_src,
            pc_shift,
            red_eyes,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HistUniforms {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewportUniforms {
    canvas_size: [f32; 2],
    image_size: [f32; 2],
    pan_offset: [f32; 2],
    zoom: f32,
    split_x: f32,
    compare_mode: u32,
    surface_mode: u32,
    color_flags: u32,
    edr_max_linear: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DownsampleUniforms {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
}

#[derive(Debug, Clone, PartialEq)]
struct PrepassKey {
    optics: OpticsSettings,
    geometry: GeometrySettings,
    denoise_luma: f32,
    denoise_chroma: f32,
    spots: Vec<SpotPatch>,
    lens_db_revision: u64,
    base_revision: u64,
}

struct CachedRawSource {
    _raw_tex: wgpu::Texture,
    raw_view: wgpu::TextureView,
    full_width: u32,
    full_height: u32,
    demosaic_uniform_buf: wgpu::Buffer,
    /// Direct demosaic bind group writing into `base_view` when running at native resolution.
    direct_demosaic_bind_group: Option<wgpu::BindGroup>,
    original_cam_to_rec2020: Mat3,
    base_uniforms: DemosaicUniforms,
}

struct LoadedGpuImage {
    width: u32,
    height: u32,
    native_width: u32,
    native_height: u32,
    is_proxy: bool,
    base_revision: u64,
    metadata: PhotoMetadata,
    raw_source: Option<CachedRawSource>,

    // Stage A / A5 / A6 / B textures
    _base_tex: wgpu::Texture,
    base_view: wgpu::TextureView,
    _pre_tex: wgpu::Texture,
    pre_view: wgpu::TextureView,
    _detail_tex: wgpu::Texture,
    detail_view: wgpu::TextureView,
    curve_lut_tex: wgpu::Texture,
    curve_lut_view: wgpu::TextureView,
    /// Lazily allocated only when `CompareMode::Before` or `CompareMode::Split` is active.
    before_tex: Option<wgpu::Texture>,
    before_view: Option<wgpu::TextureView>,
    after_tex: wgpu::Texture,
    after_view: wgpu::TextureView,

    // Stage A5 (Optics + Spots + Denoise)
    optics_uniform_buf: wgpu::Buffer,
    spots_storage_buf: wgpu::Buffer,
    spots_capacity: usize,
    optics_bind_group: wgpu::BindGroup,

    // Stage A6 (Multi-scale Pyramid H -> V, using a transient intermediate texture)
    pyramid_h_uniform_buf: wgpu::Buffer,
    pyramid_v_uniform_buf: wgpu::Buffer,

    // Stage B (Develop + Local Masks + Histogram)
    develop_uniform_buf: wgpu::Buffer,
    mask_adjs_buf: wgpu::Buffer,
    sub_masks_buf: wgpu::Buffer,
    sub_masks_capacity: usize,
    develop_bind_group: wgpu::BindGroup,

    _hist_uniform_buf: wgpu::Buffer,
    hist_storage_buf: wgpu::Buffer,
    hist_readback_buf: wgpu::Buffer,
    hist_bind_group: wgpu::BindGroup,
    viewport_bind_group: wgpu::BindGroup,
    viewport_hdr_bind_group: wgpu::BindGroup,

    last_prepass_key: Option<PrepassKey>,
    last_tone_curve: Option<ToneCurveSettings>,
    hist_map_in_flight: Arc<AtomicBool>,
    hist_map_ready: Arc<AtomicBool>,
    hist_dirty: bool,
}

/// Persistent GPU pipeline stored inside `egui_wgpu::CallbackResources` (or used headlessly).
pub struct RawrGpuPipeline {
    target_format: wgpu::TextureFormat,
    surface_mode: u32,
    adapter_label: String,

    demosaic_bgl: wgpu::BindGroupLayout,
    downsample_bgl: wgpu::BindGroupLayout,
    optics_bgl: wgpu::BindGroupLayout,
    pyramid_bgl: wgpu::BindGroupLayout,
    develop_bgl: wgpu::BindGroupLayout,
    hist_bgl: wgpu::BindGroupLayout,
    viewport_bgl: wgpu::BindGroupLayout,

    demosaic_pipeline: wgpu::ComputePipeline,
    downsample_pipeline: wgpu::ComputePipeline,
    optics_pipeline: wgpu::ComputePipeline,
    pyramid_pipeline: wgpu::ComputePipeline,
    develop_pipeline: wgpu::ComputePipeline,
    hist_pipeline: wgpu::ComputePipeline,
    viewport_pipeline: wgpu::RenderPipeline,
    viewport_hdr_pipeline: Option<wgpu::RenderPipeline>,
    viewport_shader_src: String,

    proxy_mode: ViewportProxyMode,
    compare_mode: CompareMode,

    linear_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    viewport_uniform_buf: wgpu::Buffer,
    viewport_hdr_ubo: wgpu::Buffer,

    // Creative 3D LUT texture (Rgba16Float D3, defaults to identity 2x2x2)
    lut3d_tex: wgpu::Texture,
    lut3d_view: wgpu::TextureView,
    lut3d_initialized: bool,
    has_custom_lut3d: bool,

    // AI / semantic raster mask layers (lazily upgraded from 1x1x16 placeholder to
    // 1024x1024x16 R8Unorm texture_2d_array on first raster mask upload)
    ai_masks_tex: wgpu::Texture,
    ai_masks_view: wgpu::TextureView,
    ai_masks_allocated_full: bool,
    uploaded_raster_layers: [Option<UploadedRasterLayerKey>; MAX_RASTER_MASK_LAYERS as usize],
    raster_mask_upload_count: u64,

    // Dedicated GPU depth texture for AI Lens Blur (R8Unorm, defaults to 1x1 mid-gray)
    lens_blur_depth_tex: wgpu::Texture,
    lens_blur_depth_view: wgpu::TextureView,
    lens_blur_depth_initialized: bool,
    has_lens_blur_depth_map: bool,

    // Display ICC Monitor LUT + Soft Proofing + Out-of-Gamut 3D LUTs
    display_lut_tex: wgpu::Texture,
    display_lut_view: wgpu::TextureView,
    has_display_icc_lut: bool,

    proof_lut_tex: wgpu::Texture,
    proof_lut_view: wgpu::TextureView,
    gamut_lut_tex: wgpu::Texture,
    gamut_lut_view: wgpu::TextureView,
    soft_proofing_enabled: bool,
    gamut_warning_enabled: bool,

    // Optional DCP Camera -> Rec.2020 override matrix
    dcp_cam_to_rec2020: Option<Mat3>,

    // Shared pure-Rust multi-source lens database (Lensfun + Embedded RAW + Adobe .lcp)
    lens_db: Arc<LensDatabase>,
    optics_field_a_tex: wgpu::Texture,
    optics_field_a_view: wgpu::TextureView,
    optics_field_b_tex: wgpu::Texture,
    optics_field_b_view: wgpu::TextureView,
    last_optics_info: OpticsMatchInfo,

    loaded: Option<LoadedGpuImage>,
    last_queue: Option<wgpu::Queue>,
    histogram: GpuHistogram,
    last_develop_ms: f32,
    last_prepass_ms: f32,
    last_upload_ms: f32,
}

impl RawrGpuPipeline {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        adapter_label: String,
    ) -> Self {
        let demosaic_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rawr_demosaic_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let downsample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rawr_downsample_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let optics_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rawr_optics_denoise_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let pyramid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rawr_pyramid_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let develop_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rawr_develop_bgl"),
            entries: &[
                // binding 0: pre_tex (filterable Rgba16Float for Vogel-disk bokeh sampling + textureLoad)
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 1: detail_tex
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 2: curve_lut_tex (256x1 Rgba32Float, sampled via textureLoad)
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 3: lut3d_tex (Rgba16Float 3D texture, filterable)
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 4: linear_sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // binding 5: DevelopParams uniform
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 6: mask_adjs storage buffer
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 7: sub_masks storage buffer
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 8: out_tex
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // binding 9: ai_masks_tex (8-layer 1024x1024 R8Unorm texture_2d_array)
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 10: lens_blur_depth_tex (R8Unorm depth map for AI Lens Blur)
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let hist_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rawr_histogram_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let viewport_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rawr_viewport_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 5: display_lut_tex (Monitor ICC 3D LUT)
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 6: proof_lut_tex (Soft Proof 3D LUT)
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 7: gamut_lut_tex (Out-of-Gamut Severity 3D LUT)
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rawr_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rawr_nearest_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let viewport_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_viewport_uniform_buf"),
            size: std::mem::size_of::<ViewportUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let viewport_hdr_ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_viewport_hdr_ubo"),
            size: std::mem::size_of::<ViewportUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lut3d_tex = Self::create_lut3d_texture(device, "rawr_lut3d_tex", 2);
        let lut3d_view = lut3d_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let (ai_masks_tex, ai_masks_view) = Self::create_ai_masks_texture(device, 1);

        let lens_blur_depth_tex =
            Self::create_depth_r8_texture(device, "rawr_lens_blur_depth_tex", 1, 1);
        let lens_blur_depth_view =
            lens_blur_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let display_lut_tex = Self::create_lut3d_texture(device, "rawr_display_lut_tex", 2);
        let display_lut_view = display_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let proof_lut_tex = Self::create_lut3d_texture(device, "rawr_proof_lut_tex", 2);
        let proof_lut_view = proof_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let gamut_lut_tex = Self::create_lut3d_texture(device, "rawr_gamut_lut_tex", 2);
        let gamut_lut_view = gamut_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let create_optics_field_tex = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: OPTICS_FIELD_W,
                    height: OPTICS_FIELD_H,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let optics_field_a_tex = create_optics_field_tex("rawr_optics_field_a");
        let optics_field_a_view =
            optics_field_a_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let optics_field_b_tex = create_optics_field_tex("rawr_optics_field_b");
        let optics_field_b_view =
            optics_field_b_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let demosaic_pipeline = Self::build_compute_pipeline(
            device,
            &demosaic_bgl,
            "rawr_demosaic",
            EMBEDDED_DEMOSAIC_WGSL,
        );
        let downsample_pipeline = Self::build_compute_pipeline(
            device,
            &downsample_bgl,
            "rawr_downsample",
            EMBEDDED_DOWNSAMPLE_WGSL,
        );
        let optics_pipeline = Self::build_compute_pipeline(
            device,
            &optics_bgl,
            "rawr_optics_denoise",
            EMBEDDED_OPTICS_DENOISE_WGSL,
        );
        let pyramid_pipeline = Self::build_compute_pipeline(
            device,
            &pyramid_bgl,
            "rawr_pyramid",
            EMBEDDED_PYRAMID_WGSL,
        );
        let develop_pipeline = Self::build_compute_pipeline(
            device,
            &develop_bgl,
            "rawr_develop",
            EMBEDDED_DEVELOP_WGSL,
        );
        let hist_pipeline = Self::build_compute_pipeline(
            device,
            &hist_bgl,
            "rawr_histogram",
            EMBEDDED_HISTOGRAM_WGSL,
        );
        let viewport_pipeline = Self::build_viewport_pipeline(
            device,
            &viewport_bgl,
            target_format,
            EMBEDDED_VIEWPORT_WGSL,
        );

        let surface_mode = surface_mode_for_format(target_format);
        info!(
            "Initialized rawr-gpu (6-shader pipeline) on {adapter_label} (surface={target_format:?}, mode={surface_mode})"
        );

        Self {
            target_format,
            surface_mode,
            adapter_label,
            demosaic_bgl,
            downsample_bgl,
            optics_bgl,
            pyramid_bgl,
            develop_bgl,
            hist_bgl,
            viewport_bgl,
            demosaic_pipeline,
            downsample_pipeline,
            optics_pipeline,
            pyramid_pipeline,
            develop_pipeline,
            hist_pipeline,
            viewport_pipeline,
            viewport_hdr_pipeline: None,
            viewport_shader_src: EMBEDDED_VIEWPORT_WGSL.to_owned(),
            proxy_mode: ViewportProxyMode::default(),
            compare_mode: CompareMode::default(),
            linear_sampler,
            nearest_sampler,
            viewport_uniform_buf,
            viewport_hdr_ubo,
            lut3d_tex,
            lut3d_view,
            lut3d_initialized: false,
            has_custom_lut3d: false,
            ai_masks_tex,
            ai_masks_view,
            ai_masks_allocated_full: false,
            uploaded_raster_layers: std::array::from_fn(|_| None),
            raster_mask_upload_count: 0,
            lens_blur_depth_tex,
            lens_blur_depth_view,
            lens_blur_depth_initialized: false,
            has_lens_blur_depth_map: false,
            display_lut_tex,
            display_lut_view,
            has_display_icc_lut: false,
            proof_lut_tex,
            proof_lut_view,
            gamut_lut_tex,
            gamut_lut_view,
            soft_proofing_enabled: false,
            gamut_warning_enabled: false,
            dcp_cam_to_rec2020: None,
            lens_db: Arc::new(LensDatabase::with_builtin_profiles()),
            optics_field_a_tex,
            optics_field_a_view,
            optics_field_b_tex,
            optics_field_b_view,
            last_optics_info: OpticsMatchInfo::default(),
            loaded: None,
            last_queue: None,
            histogram: GpuHistogram::default(),
            last_develop_ms: 0.0,
            last_prepass_ms: 0.0,
            last_upload_ms: 0.0,
        }
    }

    /// Hot-reloads all 6 `shaders/*.wgsl` from disk when running inside the source repo (F5 in UI).
    /// Validates all shader modules & pipelines inside a `wgpu` validation error scope before
    /// swapping live pipelines so a syntax error never crashes the app or corrupts live state.
    pub fn reload_shaders_from_disk(&mut self, device: &wgpu::Device) -> Result<(), GpuError> {
        let dir = locate_shaders_dir();
        let read = |file: &str, fallback: &str| -> String {
            dir.as_ref()
                .and_then(|d| std::fs::read_to_string(d.join(file)).ok())
                .unwrap_or_else(|| fallback.to_owned())
        };

        let demosaic_src = read("demosaic.wgsl", EMBEDDED_DEMOSAIC_WGSL);
        let optics_src = read("optics_denoise.wgsl", EMBEDDED_OPTICS_DENOISE_WGSL);
        let pyramid_src = read("pyramid.wgsl", EMBEDDED_PYRAMID_WGSL);
        let develop_src = read("develop.wgsl", EMBEDDED_DEVELOP_WGSL);
        let hist_src = read("histogram.wgsl", EMBEDDED_HISTOGRAM_WGSL);
        let viewport_src = read("viewport.wgsl", EMBEDDED_VIEWPORT_WGSL);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let new_demosaic = Self::build_compute_pipeline(
            device,
            &self.demosaic_bgl,
            "rawr_demosaic",
            &demosaic_src,
        );
        let new_optics = Self::build_compute_pipeline(
            device,
            &self.optics_bgl,
            "rawr_optics_denoise",
            &optics_src,
        );
        let new_pyramid =
            Self::build_compute_pipeline(device, &self.pyramid_bgl, "rawr_pyramid", &pyramid_src);
        let new_develop =
            Self::build_compute_pipeline(device, &self.develop_bgl, "rawr_develop", &develop_src);
        let new_hist =
            Self::build_compute_pipeline(device, &self.hist_bgl, "rawr_histogram", &hist_src);
        let new_viewport = Self::build_viewport_pipeline(
            device,
            &self.viewport_bgl,
            self.target_format,
            &viewport_src,
        );
        let new_viewport_hdr = self.viewport_hdr_pipeline.as_ref().map(|_| {
            Self::build_viewport_pipeline(
                device,
                &self.viewport_bgl,
                wgpu::TextureFormat::Rgba16Float,
                &viewport_src,
            )
        });

        if let Some(err) = pollster::block_on(scope.pop()) {
            warn!("Shader hot-reload validation failed: {err}");
            return Err(GpuError::ShaderReload(err.to_string()));
        }

        self.demosaic_pipeline = new_demosaic;
        self.optics_pipeline = new_optics;
        self.pyramid_pipeline = new_pyramid;
        self.develop_pipeline = new_develop;
        self.hist_pipeline = new_hist;
        self.viewport_shader_src = viewport_src;
        self.viewport_pipeline = new_viewport;
        if let Some(hdr_pipeline) = new_viewport_hdr {
            self.viewport_hdr_pipeline = Some(hdr_pipeline);
        }
        info!("Reloaded all 6 WGSL shaders from {:?}", dir);
        Ok(())
    }

    pub fn adapter_label(&self) -> &str {
        &self.adapter_label
    }

    pub fn has_image(&self) -> bool {
        self.loaded.is_some()
    }

    pub fn image_dimensions(&self) -> Option<(u32, u32)> {
        self.loaded.as_ref().map(|i| (i.width, i.height))
    }

    /// Returns the original full-sensor `(decoded.width, decoded.height)` even when
    /// an adaptive viewport proxy is active, keeping EXIF/HUD/aspect/crop coordinates consistent.
    pub fn native_image_dimensions(&self) -> Option<(u32, u32)> {
        self.loaded
            .as_ref()
            .map(|i| (i.native_width, i.native_height))
    }

    /// Returns `true` when the currently loaded photo is running at a GPU-downsampled
    /// proxy resolution smaller than its native sensor dimensions.
    pub fn is_active_image_proxy(&self) -> bool {
        self.loaded.as_ref().is_some_and(|i| i.is_proxy)
    }

    pub fn proxy_mode(&self) -> ViewportProxyMode {
        self.proxy_mode
    }

    pub fn set_proxy_mode(&mut self, mode: ViewportProxyMode) {
        self.proxy_mode = mode;
    }

    pub fn compare_mode(&self) -> CompareMode {
        self.compare_mode
    }

    /// Updates the active comparison mode and lazily materializes `before_tex` when
    /// switching into [`CompareMode::Before`] or [`CompareMode::Split`].
    pub fn set_compare_mode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mode: CompareMode,
    ) {
        self.compare_mode = mode;
        if mode != CompareMode::After {
            self.ensure_before_texture(device, queue);
        }
    }

    /// Returns `true` if the lazy `before_tex` baseline texture is currently allocated in VRAM.
    pub fn has_before_texture(&self) -> bool {
        self.loaded
            .as_ref()
            .is_some_and(|img| img.before_tex.is_some())
    }

    /// Lazily allocates and renders the unmodified neutral `before_tex` baseline on demand
    /// when Before/Split comparison is activated, then rebinds `viewport_bind_group`.
    pub fn ensure_before_texture(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.ensure_lut3d_initialized(queue);

        let needs_alloc = self
            .loaded
            .as_ref()
            .is_some_and(|img| img.before_tex.is_none());
        if !needs_alloc {
            return;
        }

        let Some(img) = self.loaded.as_mut() else {
            return;
        };

        let width = img.width;
        let height = img.height;
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let before_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_before_tex"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let before_view = before_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let neutral_recipe = EditRecipe::default();
        let neutral_prepass_key = PrepassKey {
            optics: neutral_recipe.optics.clone(),
            geometry: neutral_recipe.geometry.clone(),
            denoise_luma: neutral_recipe.detail.denoise_luma,
            denoise_chroma: neutral_recipe.detail.denoise_chroma,
            spots: neutral_recipe.spots.clone(),
            lens_db_revision: self.lens_db.revision(),
            base_revision: img.base_revision,
        };
        let need_neutral_prepass = img.last_prepass_key.as_ref() != Some(&neutral_prepass_key);

        if need_neutral_prepass {
            let (neutral_optics, neutral_res) = build_optics_pass_data(
                &self.lens_db,
                width,
                height,
                &neutral_recipe,
                &img.metadata,
                0,
            );
            upload_optics_field(
                queue,
                &self.optics_field_a_tex,
                &self.optics_field_b_tex,
                &neutral_res.field,
            );
            if img.last_prepass_key.is_none() {
                self.last_optics_info = neutral_res.info;
            }
            let dummy_spots = [SpotGpu::zeroed(); 1];
            queue.write_buffer(
                &img.optics_uniform_buf,
                0,
                bytemuck::bytes_of(&neutral_optics),
            );
            queue.write_buffer(
                &img.spots_storage_buf,
                0,
                bytemuck::cast_slice(&dummy_spots),
            );
            img.last_prepass_key = Some(neutral_prepass_key);
        }

        if img.last_tone_curve.as_ref() != Some(&neutral_recipe.tone_curve) {
            let neutral_curve = build_curve_lut_rgba32f(&neutral_recipe.tone_curve);
            upload_curve_lut(queue, &img.curve_lut_tex, &neutral_curve);
            img.last_tone_curve = Some(neutral_recipe.tone_curve.clone());
        }

        let dummy_adjs = [MaskAdjustGpu::zeroed(); MAX_LOCAL_MASKS];
        let dummy_sub = [SubMaskGpu::zeroed(); 1];
        queue.write_buffer(&img.mask_adjs_buf, 0, bytemuck::cast_slice(&dummy_adjs));
        queue.write_buffer(&img.sub_masks_buf, 0, bytemuck::cast_slice(&dummy_sub));

        let neutral_develop = DevelopUniforms::from_recipe(
            width,
            height,
            &neutral_recipe,
            OverlayOptions::default(),
            0,
            0,
            false,
            false,
            self.dcp_cam_to_rec2020.is_some(),
        );
        queue.write_buffer(
            &img.develop_uniform_buf,
            0,
            bytemuck::bytes_of(&neutral_develop),
        );

        let before_develop_bind_group = Self::create_develop_bind_group(
            device,
            &self.develop_bgl,
            &img.pre_view,
            &img.detail_view,
            &img.curve_lut_view,
            &self.lut3d_view,
            &self.linear_sampler,
            &img.develop_uniform_buf,
            &img.mask_adjs_buf,
            &img.sub_masks_buf,
            &before_view,
            &self.ai_masks_view,
            &self.lens_blur_depth_view,
            "rawr_before_develop_bg",
        );

        let wg_x = width.div_ceil(16);
        let wg_y = height.div_ceil(16);
        let mut before_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rawr_before_pipeline_encoder"),
        });
        if need_neutral_prepass {
            {
                let mut pass = before_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rawr_before_optics_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.optics_pipeline);
                pass.set_bind_group(0, &img.optics_bind_group, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            Self::encode_pyramid_passes(
                device,
                &self.pyramid_bgl,
                &self.pyramid_pipeline,
                &mut before_encoder,
                img,
            );
        }
        {
            let mut pass = before_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rawr_before_develop_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.develop_pipeline);
            pass.set_bind_group(0, &before_develop_bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        queue.submit(Some(before_encoder.finish()));

        img.before_tex = Some(before_tex);
        img.before_view = Some(before_view);
        self.rebuild_viewport_bind_group(device);
    }

    pub fn histogram(&self) -> &GpuHistogram {
        &self.histogram
    }

    pub fn last_develop_ms(&self) -> f32 {
        self.last_develop_ms
    }

    pub fn last_prepass_ms(&self) -> f32 {
        self.last_prepass_ms
    }

    pub fn last_upload_ms(&self) -> f32 {
        self.last_upload_ms
    }

    pub fn lens_db(&self) -> &LensDatabase {
        &self.lens_db
    }

    pub fn lens_db_arc(&self) -> Arc<LensDatabase> {
        Arc::clone(&self.lens_db)
    }

    /// Replaces the shared lens database (e.g., after loading user XML/.lcp profiles or
    /// running an upstream Lensfun DB update) and invalidates cached optics prepasses.
    pub fn set_lens_db(&mut self, db: Arc<LensDatabase>) {
        self.lens_db = db;
        if let Some(img) = self.loaded.as_mut() {
            img.last_prepass_key = None;
        }
    }

    /// Returns the most recently resolved optical profile match summary for UI display.
    pub fn last_optics_info(&self) -> &OpticsMatchInfo {
        &self.last_optics_info
    }

    pub fn has_cube_lut(&self) -> bool {
        self.has_custom_lut3d
    }

    pub fn has_lens_blur_depth_map(&self) -> bool {
        self.has_lens_blur_depth_map
    }

    /// Returns `true` once the full `1024x1024x16` `ai_masks_tex` array has been lazily allocated.
    pub fn has_full_ai_masks_texture(&self) -> bool {
        self.ai_masks_allocated_full
    }

    /// Returns the total number of raster AI mask layer uploads submitted to the GPU.
    pub fn raster_mask_upload_count(&self) -> u64 {
        self.raster_mask_upload_count
    }

    /// Uploads a dedicated single-channel `R8Unorm` depth map (`0` = far, `255` = near)
    /// for GPU-accelerated AI Lens Blur (`@binding(10)`).
    pub fn set_lens_blur_depth_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        depth_r8: &[u8],
    ) {
        let expected = (width as usize).saturating_mul(height as usize);
        if width == 0 || height == 0 || depth_r8.len() < expected {
            warn!(
                "Ignoring invalid lens blur depth map ({width}x{height}, {} bytes)",
                depth_r8.len()
            );
            return;
        }
        let max_dim = device.limits().max_texture_dimension_2d;
        let w = width.min(max_dim);
        let h = height.min(max_dim);
        let tex = Self::create_depth_r8_texture(device, "rawr_lens_blur_depth_tex", w, h);
        if w == width && h == height {
            Self::write_depth_r8_data(queue, &tex, w, h, &depth_r8[..expected]);
        } else {
            let mut cropped = Vec::with_capacity((w as usize) * (h as usize));
            for y in 0..h as usize {
                let row_start = y * width as usize;
                cropped.extend_from_slice(&depth_r8[row_start..row_start + w as usize]);
            }
            Self::write_depth_r8_data(queue, &tex, w, h, &cropped);
        }
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.lens_blur_depth_tex = tex;
        self.lens_blur_depth_view = view;
        self.lens_blur_depth_initialized = true;
        self.has_lens_blur_depth_map = true;
        self.rebuild_develop_bind_group(device);
    }

    /// Clears the uploaded Lens Blur depth map and resets `@binding(10)` to a 1x1 mid-gray texture.
    pub fn clear_lens_blur_depth_map(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let tex = Self::create_depth_r8_texture(device, "rawr_lens_blur_depth_tex", 1, 1);
        Self::write_depth_r8_data(queue, &tex, 1, 1, &[128u8]);
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.lens_blur_depth_tex = tex;
        self.lens_blur_depth_view = view;
        self.lens_blur_depth_initialized = true;
        self.has_lens_blur_depth_map = false;
        self.rebuild_develop_bind_group(device);
    }

    pub fn has_display_icc_lut(&self) -> bool {
        self.has_display_icc_lut
    }

    pub fn is_soft_proofing(&self) -> bool {
        self.soft_proofing_enabled
    }

    pub fn is_gamut_warning(&self) -> bool {
        self.gamut_warning_enabled
    }

    pub fn set_gamut_warning(&mut self, enabled: bool) {
        self.gamut_warning_enabled = enabled;
    }

    /// Installs or clears the calibrated OS Monitor ICC 3D LUT applied in `viewport.wgsl`.
    pub fn set_display_icc_lut(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lut: Option<&Lut3D>,
    ) {
        self.ensure_lut3d_initialized(queue);
        let identity = Lut3D::identity();
        let active = lut.unwrap_or(&identity);
        let (tex, view) = Self::upload_lut3d_texture(device, queue, "rawr_display_lut_tex", active);
        self.display_lut_tex = tex;
        self.display_lut_view = view;
        self.has_display_icc_lut = lut.is_some();
        self.rebuild_viewport_bind_group(device);
    }

    /// Installs or clears Soft Proofing + Out-of-Gamut Warning 3D LUTs applied in `viewport.wgsl`.
    pub fn set_soft_proof(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        proof: Option<&SoftProofLut>,
        show_gamut_warning: bool,
    ) {
        self.ensure_lut3d_initialized(queue);
        if let Some(sp) = proof {
            let (p_tex, p_view) =
                Self::upload_lut3d_texture(device, queue, "rawr_proof_lut_tex", &sp.proof_lut);
            let (g_tex, g_view) =
                Self::upload_lut3d_texture(device, queue, "rawr_gamut_lut_tex", &sp.gamut_lut);
            self.proof_lut_tex = p_tex;
            self.proof_lut_view = p_view;
            self.gamut_lut_tex = g_tex;
            self.gamut_lut_view = g_view;
            self.soft_proofing_enabled = true;
            self.gamut_warning_enabled = show_gamut_warning;
        } else {
            let identity = Lut3D::identity();
            let zero = Self::zero_lut3d();
            let (p_tex, p_view) =
                Self::upload_lut3d_texture(device, queue, "rawr_proof_lut_tex", &identity);
            let (g_tex, g_view) =
                Self::upload_lut3d_texture(device, queue, "rawr_gamut_lut_tex", &zero);
            self.proof_lut_tex = p_tex;
            self.proof_lut_view = p_view;
            self.gamut_lut_tex = g_tex;
            self.gamut_lut_view = g_view;
            self.soft_proofing_enabled = false;
            self.gamut_warning_enabled = false;
        }
        self.rebuild_viewport_bind_group(device);
    }

    pub fn dcp_matrix(&self) -> Option<Mat3> {
        self.dcp_cam_to_rec2020
    }

    /// Installs or clears a creative `.cube` 3D LUT texture (`Rgba16Float` 3D).
    /// Passing `None` resets to `Lut3D::identity()` and disables LUT blending.
    pub fn set_cube_lut(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lut: Option<&Lut3D>,
    ) {
        self.ensure_lut3d_initialized(queue);
        if lut.is_none() && !self.has_custom_lut3d {
            return;
        }
        let identity = Lut3D::identity();
        let active = lut.unwrap_or(&identity);
        let (tex, view) = Self::upload_lut3d_texture(device, queue, "rawr_lut3d_tex", active);

        self.lut3d_view = view;
        self.lut3d_tex = tex;
        self.has_custom_lut3d = lut.is_some();
        self.rebuild_develop_bind_group(device);
    }

    /// Sets or clears an optional DCP `Camera RGB -> Linear Rec.2020 (D65)` override matrix.
    /// If a RAW mosaic image is currently loaded, immediately re-runs Stage A demosaicing
    /// and invalidates the Stage A5/A6 prepass cache so the next `update_develop` updates cleanly.
    pub fn set_dcp_matrix(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam_to_rec2020: Option<Mat3>,
    ) {
        if self.dcp_cam_to_rec2020 == cam_to_rec2020 {
            return;
        }
        self.dcp_cam_to_rec2020 = cam_to_rec2020;

        let mut rebuild_vp = false;
        if let Some(loaded) = self.loaded.as_mut()
            && let Some(raw) = loaded.raw_source.as_mut()
        {
            let mat = cam_to_rec2020.unwrap_or(raw.original_cam_to_rec2020);
            let rows = mat.to_wgsl_rows();
            raw.base_uniforms.cam_to_rec2020_r0 = rows[0];
            raw.base_uniforms.cam_to_rec2020_r1 = rows[1];
            raw.base_uniforms.cam_to_rec2020_r2 = rows[2];
            queue.write_buffer(
                &raw.demosaic_uniform_buf,
                0,
                bytemuck::bytes_of(&raw.base_uniforms),
            );

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rawr_dcp_redemosaic_encoder"),
            });
            if let Some(direct_bg) = &raw.direct_demosaic_bind_group {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rawr_dcp_redemosaic_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.demosaic_pipeline);
                pass.set_bind_group(0, direct_bg, &[]);
                pass.dispatch_workgroups(
                    raw.full_width.div_ceil(16),
                    raw.full_height.div_ceil(16),
                    1,
                );
            } else {
                // Proxy active: demosaic into a transient full-res texture and downsample into base_tex.
                let full_base_tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("rawr_dcp_transient_full_base_tex"),
                    size: wgpu::Extent3d {
                        width: raw.full_width,
                        height: raw.full_height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                });
                let full_base_view =
                    full_base_tex.create_view(&wgpu::TextureViewDescriptor::default());
                let temp_demosaic_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rawr_dcp_transient_demosaic_bg"),
                    layout: &self.demosaic_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&raw.raw_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: raw.demosaic_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&full_base_view),
                        },
                    ],
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("rawr_dcp_redemosaic_proxy_pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.demosaic_pipeline);
                    pass.set_bind_group(0, &temp_demosaic_bg, &[]);
                    pass.dispatch_workgroups(
                        raw.full_width.div_ceil(16),
                        raw.full_height.div_ceil(16),
                        1,
                    );
                }
                Self::encode_downsample_pass(
                    device,
                    queue,
                    &self.downsample_bgl,
                    &self.downsample_pipeline,
                    &mut encoder,
                    (&full_base_view, raw.full_width, raw.full_height),
                    (&loaded.base_view, loaded.width, loaded.height),
                );
            }
            queue.submit(Some(encoder.finish()));

            loaded.base_revision = loaded.base_revision.wrapping_add(1);
            loaded.last_prepass_key = None;
            if loaded.before_tex.is_some() {
                loaded.before_tex = None;
                loaded.before_view = None;
                rebuild_vp = true;
            }
        }
        if rebuild_vp {
            self.rebuild_viewport_bind_group(device);
        }
    }

    /// Stage A: Uploads a decoded RAW mosaic or Linear Rec.2020 image into VRAM once,
    /// runs GPU demosaicing if mosaic (optionally downsampling to [`AUTO_PROXY_MAX_DIM`] when
    /// [`ViewportProxyMode::AutoProxy`] is active), and renders the initial After texture +
    /// histogram. `before_tex` is allocated lazily only when Before/Split compare is used.
    pub fn load_decoded_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        decoded: &DecodedImage,
        initial_recipe: &EditRecipe,
        overlays: OverlayOptions,
    ) {
        let max_working_dim = match self.proxy_mode {
            ViewportProxyMode::AutoProxy => Some(AUTO_PROXY_MAX_DIM),
            ViewportProxyMode::AlwaysFullRes => None,
        };
        self.load_decoded_image_with_proxy_limit(
            device,
            queue,
            decoded,
            initial_recipe,
            overlays,
            max_working_dim,
        );
    }

    /// Stage A with explicit adaptive proxy limit: when `max_working_dim == Some(limit)` and
    /// `decoded.width.max(decoded.height) > limit`, full-sensor demosaicing runs into a
    /// transient full-res texture which is area-averaged into a compact `(work_w, work_h)`
    /// linear Rec.2020 `base_tex`, reducing resident VRAM by ~80-95% with identical color math.
    /// Pass `max_working_dim = None` for full native sensor resolution (1:1 zoom and Export).
    pub fn load_decoded_image_with_proxy_limit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        decoded: &DecodedImage,
        initial_recipe: &EditRecipe,
        overlays: OverlayOptions,
        max_working_dim: Option<u32>,
    ) {
        let start = Instant::now();
        self.ensure_lut3d_initialized(queue);

        let max_dim = device.limits().max_texture_dimension_2d;
        let native_width = decoded.width;
        let native_height = decoded.height;
        let full_w = decoded.width.min(max_dim);
        let full_h = decoded.height.min(max_dim);
        if full_w != decoded.width || full_h != decoded.height {
            warn!(
                "Clamping image {}x{} to GPU max texture dim {max_dim}",
                decoded.width, decoded.height
            );
        }

        let (width, height, is_proxy) = match max_working_dim {
            Some(limit) if limit > 0 && full_w.max(full_h) > limit => {
                let capped_limit = limit.min(max_dim);
                let scale = f64::from(capped_limit) / f64::from(full_w.max(full_h));
                let work_w = (f64::from(full_w) * scale).round().max(1.0) as u32;
                let work_h = (f64::from(full_h) * scale).round().max(1.0) as u32;
                let (w, h) = if full_w >= full_h {
                    (capped_limit, work_h.min(capped_limit))
                } else {
                    (work_w.min(capped_limit), capped_limit)
                };
                (w, h, w < full_w || h < full_h)
            }
            _ => (full_w, full_h, false),
        };

        let full_extent = wgpu::Extent3d {
            width: full_w,
            height: full_h,
            depth_or_array_layers: 1,
        };
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let base_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_base_rec2020_tex"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let base_view = base_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let pre_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_pre_tex"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let pre_view = pre_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let detail_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_detail_tex"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let detail_view = detail_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let curve_lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_curve_lut_tex"),
            size: wgpu::Extent3d {
                width: 256,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let curve_lut_view = curve_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let after_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_after_tex"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let after_view = after_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Stage A: Upload pixel data & run GPU demosaicing if RawMosaic (full sensor -> optional GPU proxy downsample)
        let raw_source = match &decoded.pixels {
            DecodedPixels::RawMosaic {
                samples,
                cfa,
                black_level,
                white_level,
                wb_coeffs,
                cam_to_rec2020,
            } => {
                let raw_tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("rawr_raw_mosaic_r16u"),
                    size: full_extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R16Uint,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });

                if full_w == decoded.width && full_h == decoded.height {
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &raw_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        bytemuck::cast_slice(samples),
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(full_w * 2),
                            rows_per_image: Some(full_h),
                        },
                        full_extent,
                    );
                } else {
                    let mut cropped = Vec::with_capacity((full_w as usize) * (full_h as usize));
                    for y in 0..full_h as usize {
                        let start_idx = y * decoded.width as usize;
                        cropped.extend_from_slice(&samples[start_idx..start_idx + full_w as usize]);
                    }
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &raw_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        bytemuck::cast_slice(&cropped),
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(full_w * 2),
                            rows_per_image: Some(full_h),
                        },
                        full_extent,
                    );
                }

                let (mode, cfa_width, cfa_packed) = pack_cfa_uniform(cfa);
                let active_mat = self.dcp_cam_to_rec2020.unwrap_or(*cam_to_rec2020);
                let mat_rows = active_mat.to_wgsl_rows();
                let demosaic_uniforms = DemosaicUniforms {
                    width: full_w,
                    height: full_h,
                    mode,
                    cfa_width,
                    black_level: *black_level,
                    white_level: *white_level,
                    wb_coeffs: *wb_coeffs,
                    cam_to_rec2020_r0: mat_rows[0],
                    cam_to_rec2020_r1: mat_rows[1],
                    cam_to_rec2020_r2: mat_rows[2],
                    cfa_packed,
                };
                let demosaic_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rawr_demosaic_uniform_buf"),
                    size: std::mem::size_of::<DemosaicUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&demosaic_buf, 0, bytemuck::bytes_of(&demosaic_uniforms));

                let raw_view = raw_tex.create_view(&wgpu::TextureViewDescriptor::default());
                let direct_demosaic_bind_group = if !is_proxy {
                    let demosaic_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("rawr_demosaic_bg"),
                        layout: &self.demosaic_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&raw_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: demosaic_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&base_view),
                            },
                        ],
                    });

                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("rawr_demosaic_encoder"),
                        });
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("rawr_demosaic_pass"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.demosaic_pipeline);
                        pass.set_bind_group(0, &demosaic_bg, &[]);
                        pass.dispatch_workgroups(full_w.div_ceil(16), full_h.div_ceil(16), 1);
                    }
                    queue.submit(Some(encoder.finish()));
                    Some(demosaic_bg)
                } else {
                    // Proxy mode: run full-sensor demosaic into a transient Rgba16Float texture,
                    // then area-average downsample into the compact working base_tex and drop it.
                    let full_base_tex = device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("rawr_transient_full_base_tex"),
                        size: full_extent,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::STORAGE_BINDING,
                        view_formats: &[],
                    });
                    let full_base_view =
                        full_base_tex.create_view(&wgpu::TextureViewDescriptor::default());
                    let demosaic_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("rawr_demosaic_proxy_bg"),
                        layout: &self.demosaic_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&raw_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: demosaic_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&full_base_view),
                            },
                        ],
                    });

                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("rawr_demosaic_proxy_encoder"),
                        });
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("rawr_demosaic_proxy_pass"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.demosaic_pipeline);
                        pass.set_bind_group(0, &demosaic_bg, &[]);
                        pass.dispatch_workgroups(full_w.div_ceil(16), full_h.div_ceil(16), 1);
                    }
                    Self::encode_downsample_pass(
                        device,
                        queue,
                        &self.downsample_bgl,
                        &self.downsample_pipeline,
                        &mut encoder,
                        (&full_base_view, full_w, full_h),
                        (&base_view, width, height),
                    );
                    queue.submit(Some(encoder.finish()));
                    None
                };

                Some(CachedRawSource {
                    _raw_tex: raw_tex,
                    raw_view,
                    full_width: full_w,
                    full_height: full_h,
                    demosaic_uniform_buf: demosaic_buf,
                    direct_demosaic_bind_group,
                    original_cam_to_rec2020: *cam_to_rec2020,
                    base_uniforms: demosaic_uniforms,
                })
            }
            DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
                let upload_linear = |dst_tex: &wgpu::Texture| {
                    if full_w == decoded.width && full_h == decoded.height {
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: dst_tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            bytemuck::cast_slice(rgba_f16),
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(full_w * 8),
                                rows_per_image: Some(full_h),
                            },
                            full_extent,
                        );
                    } else {
                        let mut cropped =
                            Vec::with_capacity((full_w as usize) * (full_h as usize) * 4);
                        for y in 0..full_h as usize {
                            let start_idx = y * decoded.width as usize * 4;
                            cropped.extend_from_slice(
                                &rgba_f16[start_idx..start_idx + full_w as usize * 4],
                            );
                        }
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: dst_tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            bytemuck::cast_slice(&cropped),
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(full_w * 8),
                                rows_per_image: Some(full_h),
                            },
                            full_extent,
                        );
                    }
                };

                if !is_proxy {
                    upload_linear(&base_tex);
                } else {
                    let full_base_tex = device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("rawr_transient_linear_full_base_tex"),
                        size: full_extent,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    });
                    upload_linear(&full_base_tex);
                    let full_base_view =
                        full_base_tex.create_view(&wgpu::TextureViewDescriptor::default());

                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("rawr_linear_proxy_downsample_encoder"),
                        });
                    Self::encode_downsample_pass(
                        device,
                        queue,
                        &self.downsample_bgl,
                        &self.downsample_pipeline,
                        &mut encoder,
                        (&full_base_view, full_w, full_h),
                        (&base_view, width, height),
                    );
                    queue.submit(Some(encoder.finish()));
                }
                None
            }
        };

        // Stage A5 resources (Optics + Spots + Denoise)
        let optics_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_optics_uniform_buf"),
            size: std::mem::size_of::<OpticsDenoiseUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let spots_storage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_spots_storage_buf"),
            size: (INITIAL_SPOTS_CAPACITY * std::mem::size_of::<SpotGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let optics_bind_group = Self::create_optics_bind_group(
            device,
            &self.optics_bgl,
            &base_view,
            &self.linear_sampler,
            &optics_uniform_buf,
            &spots_storage_buf,
            &pre_view,
            &self.optics_field_a_view,
            &self.optics_field_b_view,
        );

        // Stage A6 uniforms (Pyramid H -> V; intermediate texture is allocated transiently on demand)
        let pyramid_h_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_pyramid_h_uniform_buf"),
            size: std::mem::size_of::<PyramidUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pyramid_v_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_pyramid_v_uniform_buf"),
            size: std::mem::size_of::<PyramidUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pyr_h = PyramidUniforms {
            width,
            height,
            pass_dir: 0,
            _pad0: 0,
        };
        let pyr_v = PyramidUniforms {
            width,
            height,
            pass_dir: 1,
            _pad0: 0,
        };
        queue.write_buffer(&pyramid_h_uniform_buf, 0, bytemuck::bytes_of(&pyr_h));
        queue.write_buffer(&pyramid_v_uniform_buf, 0, bytemuck::bytes_of(&pyr_v));

        // Stage B resources (Develop + Local Masks)
        let develop_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_develop_uniform_buf"),
            size: std::mem::size_of::<DevelopUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mask_adjs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_mask_adjs_buf"),
            size: (MAX_LOCAL_MASKS * std::mem::size_of::<MaskAdjustGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sub_masks_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_sub_masks_buf"),
            size: (INITIAL_SUBMASK_CAPACITY * std::mem::size_of::<SubMaskGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let develop_bind_group = Self::create_develop_bind_group(
            device,
            &self.develop_bgl,
            &pre_view,
            &detail_view,
            &curve_lut_view,
            &self.lut3d_view,
            &self.linear_sampler,
            &develop_uniform_buf,
            &mask_adjs_buf,
            &sub_masks_buf,
            &after_view,
            &self.ai_masks_view,
            &self.lens_blur_depth_view,
            "rawr_develop_bg",
        );

        // Histogram resources
        let hist_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_hist_uniform_buf"),
            size: std::mem::size_of::<HistUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hist_uniforms = HistUniforms {
            width,
            height,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&hist_uniform_buf, 0, bytemuck::bytes_of(&hist_uniforms));

        let hist_bytes = (1088 * std::mem::size_of::<u32>()) as u64;
        let hist_storage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_hist_storage_buf"),
            size: hist_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hist_readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_hist_readback_buf"),
            size: hist_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let hist_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rawr_hist_bg"),
            layout: &self.hist_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&after_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hist_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: hist_storage_buf.as_entire_binding(),
                },
            ],
        });

        // Bind `after_view` to both before & after slots initially while `before_tex` is None.
        let viewport_bind_group = Self::create_viewport_bind_group(
            device,
            &self.viewport_bgl,
            &after_view,
            &after_view,
            &self.linear_sampler,
            &self.nearest_sampler,
            &self.viewport_uniform_buf,
            &self.display_lut_view,
            &self.proof_lut_view,
            &self.gamut_lut_view,
        );
        let viewport_hdr_bind_group = Self::create_viewport_bind_group(
            device,
            &self.viewport_bgl,
            &after_view,
            &after_view,
            &self.linear_sampler,
            &self.nearest_sampler,
            &self.viewport_hdr_ubo,
            &self.display_lut_view,
            &self.proof_lut_view,
            &self.gamut_lut_view,
        );

        self.loaded = Some(LoadedGpuImage {
            width,
            height,
            native_width,
            native_height,
            is_proxy,
            base_revision: 0,
            metadata: decoded.metadata.clone(),
            raw_source,
            _base_tex: base_tex,
            base_view,
            _pre_tex: pre_tex,
            pre_view,
            _detail_tex: detail_tex,
            detail_view,
            curve_lut_tex,
            curve_lut_view,
            before_tex: None,
            before_view: None,
            after_tex,
            after_view,
            optics_uniform_buf,
            spots_storage_buf,
            spots_capacity: INITIAL_SPOTS_CAPACITY,
            optics_bind_group,
            pyramid_h_uniform_buf,
            pyramid_v_uniform_buf,
            develop_uniform_buf,
            mask_adjs_buf,
            sub_masks_buf,
            sub_masks_capacity: INITIAL_SUBMASK_CAPACITY,
            develop_bind_group,
            _hist_uniform_buf: hist_uniform_buf,
            hist_storage_buf,
            hist_readback_buf,
            hist_bind_group,
            viewport_bind_group,
            viewport_hdr_bind_group,
            last_prepass_key: None,
            last_tone_curve: None,
            hist_map_in_flight: Arc::new(AtomicBool::new(false)),
            hist_map_ready: Arc::new(AtomicBool::new(false)),
            hist_dirty: false,
        });

        self.last_upload_ms = start.elapsed().as_secs_f32() * 1000.0;
        self.update_develop(device, queue, initial_recipe, overlays);
    }

    /// Stage A5/A6 (dirty-checked) + Stage B: Runs optics/denoise/pyramid only when
    /// optics/geometry/denoise/spots/lens DB changed, then executes the interactive
    /// develop + GPU histogram compute passes on VRAM textures.
    pub fn update_develop(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        recipe: &EditRecipe,
        overlays: OverlayOptions,
    ) {
        self.last_queue = Some(queue.clone());
        self.poll_histogram(device, false);
        self.ensure_lut3d_initialized(queue);
        if self.compare_mode != CompareMode::After {
            self.ensure_before_texture(device, queue);
        }

        let Some(img) = self.loaded.as_mut() else {
            return;
        };

        let width = img.width;
        let height = img.height;
        let wg_x = width.div_ceil(16);
        let wg_y = height.div_ceil(16);

        // 1. Dirty-check Stage A5 (optics_denoise) + Stage A6 (pyramid H/V)
        let prepass_key = PrepassKey {
            optics: recipe.optics.clone(),
            geometry: recipe.geometry.clone(),
            denoise_luma: recipe.detail.denoise_luma,
            denoise_chroma: recipe.detail.denoise_chroma,
            spots: recipe.spots.clone(),
            lens_db_revision: self.lens_db.revision(),
            base_revision: img.base_revision,
        };
        let prepass_dirty = img.last_prepass_key.as_ref() != Some(&prepass_key);

        let prepass_start = Instant::now();
        if prepass_dirty {
            let (spot_count, spot_gpu) = pack_spots(&recipe.spots);
            if spot_gpu.len() > img.spots_capacity {
                let new_cap = spot_gpu
                    .len()
                    .next_power_of_two()
                    .max(INITIAL_SPOTS_CAPACITY);
                img.spots_storage_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rawr_spots_storage_buf"),
                    size: (new_cap * std::mem::size_of::<SpotGpu>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                img.spots_capacity = new_cap;
                img.optics_bind_group = Self::create_optics_bind_group(
                    device,
                    &self.optics_bgl,
                    &img.base_view,
                    &self.linear_sampler,
                    &img.optics_uniform_buf,
                    &img.spots_storage_buf,
                    &img.pre_view,
                    &self.optics_field_a_view,
                    &self.optics_field_b_view,
                );
            }
            let (optics_uniforms, optics_res) = build_optics_pass_data(
                &self.lens_db,
                width,
                height,
                recipe,
                &img.metadata,
                spot_count,
            );
            upload_optics_field(
                queue,
                &self.optics_field_a_tex,
                &self.optics_field_b_tex,
                &optics_res.field,
            );
            self.last_optics_info = optics_res.info;
            queue.write_buffer(
                &img.optics_uniform_buf,
                0,
                bytemuck::bytes_of(&optics_uniforms),
            );
            queue.write_buffer(&img.spots_storage_buf, 0, bytemuck::cast_slice(&spot_gpu));
            img.last_prepass_key = Some(prepass_key);
        }

        // 2. Upload Tone Curve 256x1 LUT if changed
        if img.last_tone_curve.as_ref() != Some(&recipe.tone_curve) {
            let curve_data = build_curve_lut_rgba32f(&recipe.tone_curve);
            upload_curve_lut(queue, &img.curve_lut_tex, &curve_data);
            img.last_tone_curve = Some(recipe.tone_curve.clone());
        }

        // 3. Upload local masks, flattened sub-masks, and AI raster mask layers
        let (mask_count, submask_count, mask_adjs, sub_masks, raster_layers) =
            pack_masks(&recipe.masks);
        let mut rebuild_develop_bg = false;
        if !raster_layers.is_empty() && !self.ai_masks_allocated_full {
            let (tex, view) = Self::create_ai_masks_texture(device, RASTER_MASK_DIM);
            self.ai_masks_tex = tex;
            self.ai_masks_view = view;
            self.ai_masks_allocated_full = true;
            self.uploaded_raster_layers = std::array::from_fn(|_| None);
            rebuild_develop_bg = true;
        }
        let used_raster_layers = raster_layers.len();
        for (layer_idx, layer) in raster_layers.into_iter().enumerate() {
            let alpha_ptr = layer.alpha_r8.as_ptr() as usize;
            let alpha_len = layer.alpha_r8.len();
            let alpha_hash = fast_alpha_fingerprint(layer.alpha_r8);
            let needs_upload = match &self.uploaded_raster_layers[layer_idx] {
                Some(cached) => {
                    cached.layer_id != layer.layer_id
                        || cached.width != layer.width
                        || cached.height != layer.height
                        || cached.alpha_ptr != alpha_ptr
                        || cached.alpha_len != alpha_len
                        || cached.alpha_hash != alpha_hash
                }
                None => true,
            };
            if needs_upload {
                let layer_bytes =
                    resample_alpha_r8_to_mask_dim(layer.width, layer.height, layer.alpha_r8);
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.ai_masks_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer_idx as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    layer_bytes.as_ref(),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(RASTER_MASK_DIM),
                        rows_per_image: Some(RASTER_MASK_DIM),
                    },
                    wgpu::Extent3d {
                        width: RASTER_MASK_DIM,
                        height: RASTER_MASK_DIM,
                        depth_or_array_layers: 1,
                    },
                );
                self.raster_mask_upload_count += 1;
                self.uploaded_raster_layers[layer_idx] = Some(UploadedRasterLayerKey {
                    layer_id: layer.layer_id.to_owned(),
                    width: layer.width,
                    height: layer.height,
                    alpha_ptr,
                    alpha_len,
                    alpha_hash,
                });
            }
        }
        for slot in &mut self.uploaded_raster_layers[used_raster_layers..] {
            *slot = None;
        }
        if sub_masks.len() > img.sub_masks_capacity {
            let new_cap = sub_masks
                .len()
                .next_power_of_two()
                .max(INITIAL_SUBMASK_CAPACITY);
            img.sub_masks_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rawr_sub_masks_buf"),
                size: (new_cap * std::mem::size_of::<SubMaskGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            img.sub_masks_capacity = new_cap;
            rebuild_develop_bg = true;
        }
        if rebuild_develop_bg {
            img.develop_bind_group = Self::create_develop_bind_group(
                device,
                &self.develop_bgl,
                &img.pre_view,
                &img.detail_view,
                &img.curve_lut_view,
                &self.lut3d_view,
                &self.linear_sampler,
                &img.develop_uniform_buf,
                &img.mask_adjs_buf,
                &img.sub_masks_buf,
                &img.after_view,
                &self.ai_masks_view,
                &self.lens_blur_depth_view,
                "rawr_develop_bg",
            );
        }

        queue.write_buffer(&img.mask_adjs_buf, 0, bytemuck::cast_slice(&mask_adjs));
        queue.write_buffer(&img.sub_masks_buf, 0, bytemuck::cast_slice(&sub_masks));

        // 4. Upload DevelopParams uniform
        let dev_start = Instant::now();
        let uniforms = DevelopUniforms::from_recipe(
            width,
            height,
            recipe,
            overlays,
            mask_count,
            submask_count,
            self.has_custom_lut3d,
            self.has_lens_blur_depth_map,
            self.dcp_cam_to_rec2020.is_some(),
        );
        queue.write_buffer(&img.develop_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        // 5. Record compute passes in a single command encoder
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rawr_develop_and_hist_encoder"),
        });

        if prepass_dirty {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rawr_optics_denoise_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.optics_pipeline);
                pass.set_bind_group(0, &img.optics_bind_group, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            Self::encode_pyramid_passes(
                device,
                &self.pyramid_bgl,
                &self.pyramid_pipeline,
                &mut encoder,
                img,
            );
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rawr_develop_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.develop_pipeline);
            pass.set_bind_group(0, &img.develop_bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        let start_hist_copy = !img.hist_map_in_flight.load(Ordering::Acquire);
        if start_hist_copy {
            img.hist_dirty = false;
            encoder.clear_buffer(&img.hist_storage_buf, 0, None);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rawr_histogram_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.hist_pipeline);
                pass.set_bind_group(0, &img.hist_bind_group, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            encoder.copy_buffer_to_buffer(
                &img.hist_storage_buf,
                0,
                &img.hist_readback_buf,
                0,
                (1088 * std::mem::size_of::<u32>()) as u64,
            );
        } else {
            // A previous histogram readback is still in flight; mark dirty so poll_histogram
            // dispatches a clean follow-up pass once the current readback completes.
            img.hist_dirty = true;
        }

        queue.submit(Some(encoder.finish()));

        if start_hist_copy {
            img.hist_map_in_flight.store(true, Ordering::Release);
            img.hist_map_ready.store(false, Ordering::Release);
            let ready_flag = Arc::clone(&img.hist_map_ready);
            let in_flight_flag = Arc::clone(&img.hist_map_in_flight);
            img.hist_readback_buf
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        ready_flag.store(true, Ordering::Release);
                    } else {
                        in_flight_flag.store(false, Ordering::Release);
                    }
                });
        }

        if prepass_dirty {
            self.last_prepass_ms = prepass_start.elapsed().as_secs_f32() * 1000.0;
        }
        self.last_develop_ms = dev_start.elapsed().as_secs_f32() * 1000.0;
    }

    fn dispatch_followup_histogram(&mut self, device: &wgpu::Device) -> bool {
        let Some(queue) = self.last_queue.clone() else {
            return false;
        };
        let Some(img) = self.loaded.as_mut() else {
            return false;
        };
        if !img.hist_dirty || img.hist_map_in_flight.load(Ordering::Acquire) {
            return false;
        }
        img.hist_dirty = false;

        let wg_x = img.width.div_ceil(16);
        let wg_y = img.height.div_ceil(16);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rawr_histogram_followup_encoder"),
        });
        encoder.clear_buffer(&img.hist_storage_buf, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rawr_histogram_followup_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.hist_pipeline);
            pass.set_bind_group(0, &img.hist_bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        encoder.copy_buffer_to_buffer(
            &img.hist_storage_buf,
            0,
            &img.hist_readback_buf,
            0,
            (1088 * std::mem::size_of::<u32>()) as u64,
        );
        queue.submit(Some(encoder.finish()));

        img.hist_map_in_flight.store(true, Ordering::Release);
        img.hist_map_ready.store(false, Ordering::Release);
        let ready_flag = Arc::clone(&img.hist_map_ready);
        let in_flight_flag = Arc::clone(&img.hist_map_in_flight);
        img.hist_readback_buf
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    ready_flag.store(true, Ordering::Release);
                } else {
                    in_flight_flag.store(false, Ordering::Release);
                }
            });
        true
    }

    /// Polls for async GPU histogram completion; pass `blocking = true` in headless tests.
    pub fn poll_histogram(&mut self, device: &wgpu::Device, blocking: bool) -> bool {
        let mut updated = false;
        loop {
            let (in_flight, dirty) = match &self.loaded {
                Some(img) => (
                    img.hist_map_in_flight.load(Ordering::Acquire),
                    img.hist_dirty,
                ),
                None => return updated,
            };

            if !in_flight {
                if dirty && self.dispatch_followup_histogram(device) && blocking {
                    continue;
                }
                return updated;
            }

            let poll_type = if blocking {
                wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                }
            } else {
                wgpu::PollType::Poll
            };
            let _ = device.poll(poll_type);

            let mapped_ready = self
                .loaded
                .as_ref()
                .is_some_and(|img| img.hist_map_ready.load(Ordering::Acquire));
            if !mapped_ready {
                return updated;
            }

            if let Some(img) = &self.loaded {
                let slice = img.hist_readback_buf.slice(..);
                if let Ok(view) = slice.get_mapped_range() {
                    let raw_bins: &[u32] = bytemuck::cast_slice(&view);
                    if raw_bins.len() == 1088 {
                        let mut bins = [0u32; 1088];
                        bins.copy_from_slice(raw_bins);
                        let total = u64::from(img.width) * u64::from(img.height);
                        self.histogram = GpuHistogram::from_raw_bins(&bins, total);
                    }
                }
                img.hist_readback_buf.unmap();
                img.hist_map_ready.store(false, Ordering::Release);
                img.hist_map_in_flight.store(false, Ordering::Release);
                updated = true;
            }

            if self.dispatch_followup_histogram(device) && blocking {
                continue;
            }
            return updated;
        }
    }

    /// Reads back a single developed pixel `(x, y)` for automated headless verification.
    pub fn readback_pixel_f32(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        x: u32,
        y: u32,
    ) -> Option<[f32; 4]> {
        let img = self.loaded.as_ref()?;
        Self::readback_texture_pixel_f32(device, queue, &img.after_tex, img.width, img.height, x, y)
    }

    /// Reads back a single pixel `(x, y)` from the lazy `before_tex` baseline when allocated.
    pub fn readback_before_pixel_f32(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        x: u32,
        y: u32,
    ) -> Option<[f32; 4]> {
        let img = self.loaded.as_ref()?;
        let before_tex = img.before_tex.as_ref()?;
        Self::readback_texture_pixel_f32(device, queue, before_tex, img.width, img.height, x, y)
    }

    fn readback_texture_pixel_f32(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
        x: u32,
        y: u32,
    ) -> Option<[f32; 4]> {
        if x >= width || y >= height {
            return None;
        }
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_pixel_readback"),
            size: wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rawr_pixel_readback_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let ready = Arc::new(AtomicBool::new(false));
        let ready_clone = Arc::clone(&ready);
        staging
            .slice(0..8)
            .map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    ready_clone.store(true, Ordering::Release);
                }
            });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        if !ready.load(Ordering::Acquire) {
            return None;
        }
        let rgba = {
            let view = staging.slice(0..8).get_mapped_range().ok()?;
            let halves: &[u16] = bytemuck::cast_slice(&view);
            [
                half::f16::from_bits(halves[0]).to_f32(),
                half::f16::from_bits(halves[1]).to_f32(),
                half::f16::from_bits(halves[2]).to_f32(),
                half::f16::from_bits(halves[3]).to_f32(),
            ]
        };
        staging.unmap();
        Some(rgba)
    }

    /// Reads back the entire developed `after_tex` (`Rgba16Float` display-referred sRGB
    /// `[0.0, 1.0]`) into tightly packed 16-bit RGBA (`[0, 65535]`) for WYSIWYG export.
    ///
    /// Streams in horizontal strips through a single bounded staging buffer
    /// (`<= min(max_buffer_size / 2, 64 MiB)`) so 100+ MP exports never exceed `wgpu`
    /// `max_buffer_size` limits and peak staging RAM stays bounded, while unpacking each
    /// strip's `f16 -> f32 -> u16` conversion in parallel via `rayon`.
    pub fn readback_after_rgba16_srgb(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(u32, u32, Vec<u16>)> {
        let img = self.loaded.as_ref()?;
        let width = img.width;
        let height = img.height;
        if width == 0 || height == 0 {
            return Some((width, height, Vec::new()));
        }

        let unpadded_row_bytes = width.checked_mul(8)?; // Rgba16Float = 4 * 2 bytes
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row_bytes = unpadded_row_bytes.div_ceil(align).checked_mul(align)?;
        let max_buf = device.limits().max_buffer_size;
        if u64::from(padded_row_bytes) > max_buf {
            warn!(
                "Export readback row ({padded_row_bytes} B) exceeds GPU max_buffer_size ({max_buf} B)"
            );
            return None;
        }

        let max_strip_bytes = (max_buf / 2)
            .min(64 * 1024 * 1024)
            .max(u64::from(padded_row_bytes));
        let strip_max_h = ((max_strip_bytes / u64::from(padded_row_bytes)) as u32)
            .max(1)
            .min(height);
        let staging_size = u64::from(padded_row_bytes) * u64::from(strip_max_h);

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_export_readback_staging"),
            size: staging_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let row_u16 = (width as usize).checked_mul(4)?;
        let total_u16 = row_u16.checked_mul(height as usize)?;
        let mut out = vec![0u16; total_u16];

        let stride = padded_row_bytes as usize;
        let row_len = unpadded_row_bytes as usize;

        let mut y = 0u32;
        while y < height {
            let strip_h = (height - y).min(strip_max_h);
            let strip_bytes = u64::from(padded_row_bytes) * u64::from(strip_h);

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rawr_export_readback_encoder"),
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &img.after_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_row_bytes),
                        rows_per_image: Some(strip_h),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height: strip_h,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(Some(encoder.finish()));

            let ready = Arc::new(AtomicBool::new(false));
            let ready_clone = Arc::clone(&ready);
            let slice = staging.slice(0..strip_bytes);
            slice.map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    ready_clone.store(true, Ordering::Release);
                }
            });
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            if !ready.load(Ordering::Acquire) {
                return None;
            }

            {
                let view = slice.get_mapped_range().ok()?;
                let raw_bytes: &[u8] = &view;
                let dst_start = (y as usize) * row_u16;
                let dst_end = dst_start + (strip_h as usize) * row_u16;
                out[dst_start..dst_end]
                    .par_chunks_exact_mut(row_u16)
                    .enumerate()
                    .for_each(|(local_y, dst_row)| {
                        let row = &raw_bytes[local_y * stride..local_y * stride + row_len];
                        let halves: &[u16] = bytemuck::cast_slice(row);
                        for (dst, &bits) in dst_row.iter_mut().zip(halves) {
                            let v = half::f16::from_bits(bits).to_f32();
                            let clamped = if v.is_finite() {
                                v.clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            *dst = (clamped * 65535.0 + 0.5) as u16;
                        }
                    });
            }
            staging.unmap();
            y += strip_h;
        }

        Some((width, height, out))
    }

    /// Runs the complete 6-stage GPU pipeline on `decoded` + `recipe` with all diagnostic
    /// overlays disabled and returns tightly packed 16-bit sRGB RGBA pixels `(w, h, Vec<u16>)`.
    /// Gives `rawr-export` 100% WYSIWYG parity with the live viewport.
    pub fn render_decoded_to_rgba16_srgb(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        decoded: &DecodedImage,
        recipe: &EditRecipe,
    ) -> Option<(u32, u32, Vec<u16>)> {
        // Unconditionally resolve and apply both DCP matrix and 3D LUT for this recipe so
        // a previous photo's DCP profile or .cube LUT can never leak onto the next photo.
        let dcp_mat = recipe
            .dcp_path
            .as_deref()
            .and_then(|p| DcpProfile::from_file(Path::new(p)).ok())
            .and_then(|dcp| dcp.camera_to_rec2020());
        self.set_dcp_matrix(device, queue, dcp_mat);

        let lut = recipe
            .lut_path
            .as_deref()
            .and_then(|p| Lut3D::from_file(Path::new(p)).ok());
        self.set_cube_lut(device, queue, lut.as_ref());

        // Exports, Print, Book, Slideshow, and AI Readback ALWAYS run at full native sensor resolution
        // without allocating a lazy `before_tex`.
        let saved_compare = self.compare_mode;
        self.compare_mode = CompareMode::After;
        self.load_decoded_image_with_proxy_limit(
            device,
            queue,
            decoded,
            recipe,
            OverlayOptions::default(),
            None,
        );
        self.compare_mode = saved_compare;
        self.poll_histogram(device, true);
        self.readback_after_rgba16_srgb(device, queue)
    }

    fn ensure_lut3d_initialized(&mut self, queue: &wgpu::Queue) {
        if !self.lens_blur_depth_initialized {
            Self::write_depth_r8_data(queue, &self.lens_blur_depth_tex, 1, 1, &[128u8]);
            self.lens_blur_depth_initialized = true;
        }
        if self.lut3d_initialized {
            return;
        }
        let identity = Lut3D::identity();
        let zero = Self::zero_lut3d();
        Self::write_lut3d_data(queue, &self.lut3d_tex, &identity);
        Self::write_lut3d_data(queue, &self.display_lut_tex, &identity);
        Self::write_lut3d_data(queue, &self.proof_lut_tex, &identity);
        Self::write_lut3d_data(queue, &self.gamut_lut_tex, &zero);
        self.lut3d_initialized = true;
    }

    fn create_ai_masks_texture(
        device: &wgpu::Device,
        dim: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_ai_masks_tex"),
            size: wgpu::Extent3d {
                width: dim.max(1),
                height: dim.max(1),
                depth_or_array_layers: MAX_RASTER_MASK_LAYERS,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("rawr_ai_masks_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        (tex, view)
    }

    fn create_depth_r8_texture(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
    ) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn write_depth_r8_data(
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
        data: &[u8],
    ) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }

    fn rebuild_develop_bind_group(&mut self, device: &wgpu::Device) {
        if let Some(loaded) = self.loaded.as_mut() {
            loaded.develop_bind_group = Self::create_develop_bind_group(
                device,
                &self.develop_bgl,
                &loaded.pre_view,
                &loaded.detail_view,
                &loaded.curve_lut_view,
                &self.lut3d_view,
                &self.linear_sampler,
                &loaded.develop_uniform_buf,
                &loaded.mask_adjs_buf,
                &loaded.sub_masks_buf,
                &loaded.after_view,
                &self.ai_masks_view,
                &self.lens_blur_depth_view,
                "rawr_develop_bg",
            );
        }
    }

    fn zero_lut3d() -> Lut3D {
        Lut3D {
            title: "Zero".to_owned(),
            size: 2,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            data: vec![[0.0; 3]; 8],
        }
    }

    fn write_lut3d_data(queue: &wgpu::Queue, tex: &wgpu::Texture, lut: &Lut3D) {
        let size = lut.size.max(2);
        let bits = lut.to_rgba16f_bits();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&bits),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size * 8),
                rows_per_image: Some(size),
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: size,
            },
        );
    }

    fn upload_lut3d_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        lut: &Lut3D,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let size = lut.size.max(2);
        let tex = Self::create_lut3d_texture(device, label, size);
        Self::write_lut3d_data(queue, &tex, lut);
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    /// Renders the currently loaded GPU-resident photo directly into an extended-linear
    /// HDR / EDR `Rgba16Float` surface (e.g., Apple XDR `kCGColorSpaceExtendedLinearSRGB`
    /// or Windows scRGB), preserving specular highlights strictly above SDR `1.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_hdr_surface(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        canvas_size: [f32; 2],
        zoom: f32,
        pan_offset: [f32; 2],
        compare_mode: CompareMode,
        split_x: f32,
        edr_headroom: f32,
    ) {
        self.compare_mode = compare_mode;
        if compare_mode != CompareMode::After {
            self.ensure_before_texture(device, queue);
        }

        if self.viewport_hdr_pipeline.is_none() {
            self.viewport_hdr_pipeline = Some(Self::build_viewport_pipeline(
                device,
                &self.viewport_bgl,
                wgpu::TextureFormat::Rgba16Float,
                &self.viewport_shader_src,
            ));
        }

        if let Some(loaded) = &self.loaded {
            let edr_max_linear = if edr_headroom.is_finite() {
                edr_headroom.clamp(1.0, 16.0)
            } else {
                1.0
            };
            let uniforms = ViewportUniforms {
                canvas_size: [canvas_size[0].max(1.0), canvas_size[1].max(1.0)],
                image_size: [loaded.width as f32, loaded.height as f32],
                pan_offset,
                zoom: zoom.max(1e-4),
                split_x: split_x.clamp(0.0, 1.0),
                compare_mode: compare_mode.as_u32(),
                surface_mode: 2,
                color_flags: 0,
                edr_max_linear,
            };
            queue.write_buffer(&self.viewport_hdr_ubo, 0, bytemuck::bytes_of(&uniforms));
        }

        // Calibrated neutral studio matte (#333333) in linear sRGB.
        let darkroom_linear_bg = wgpu::Color {
            r: 0.033104767,
            g: 0.033104767,
            b: 0.033104767,
            a: 1.0,
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rawr_viewport_hdr_encoder"),
        });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rawr_viewport_hdr_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(darkroom_linear_bg),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let (Some(hdr_pipeline), Some(loaded)) = (&self.viewport_hdr_pipeline, &self.loaded)
            {
                rpass.set_pipeline(hdr_pipeline);
                rpass.set_bind_group(0, &loaded.viewport_hdr_bind_group, &[]);
                rpass.draw(0..3, 0..1);
            }
        }
        queue.submit(Some(encoder.finish()));
    }

    fn encode_pyramid_passes(
        device: &wgpu::Device,
        pyramid_bgl: &wgpu::BindGroupLayout,
        pyramid_pipeline: &wgpu::ComputePipeline,
        encoder: &mut wgpu::CommandEncoder,
        img: &LoadedGpuImage,
    ) {
        let pyramid_tmp_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_transient_pyramid_tmp_tex"),
            size: wgpu::Extent3d {
                width: img.width,
                height: img.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let pyramid_tmp_view = pyramid_tmp_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let pyramid_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rawr_transient_pyramid_h_bg"),
            layout: pyramid_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&img.pre_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: img.pyramid_h_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&pyramid_tmp_view),
                },
            ],
        });
        let pyramid_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rawr_transient_pyramid_v_bg"),
            layout: pyramid_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&pyramid_tmp_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: img.pyramid_v_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&img.detail_view),
                },
            ],
        });

        let wg_x = img.width.div_ceil(16);
        let wg_y = img.height.div_ceil(16);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rawr_pyramid_h_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pyramid_pipeline);
            pass.set_bind_group(0, &pyramid_h_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rawr_pyramid_v_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pyramid_pipeline);
            pass.set_bind_group(0, &pyramid_v_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
    }

    fn encode_downsample_pass(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        downsample_bgl: &wgpu::BindGroupLayout,
        downsample_pipeline: &wgpu::ComputePipeline,
        encoder: &mut wgpu::CommandEncoder,
        src: (&wgpu::TextureView, u32, u32),
        dst: (&wgpu::TextureView, u32, u32),
    ) {
        let (src_view, src_w, src_h) = src;
        let (dst_view, dst_w, dst_h) = dst;
        let uniforms = DownsampleUniforms {
            src_w,
            src_h,
            dst_w,
            dst_h,
        };
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_downsample_uniform_buf"),
            size: std::mem::size_of::<DownsampleUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rawr_downsample_bg"),
            layout: downsample_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(dst_view),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rawr_downsample_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(downsample_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(dst_w.div_ceil(16), dst_h.div_ceil(16), 1);
    }

    fn rebuild_viewport_bind_group(&mut self, device: &wgpu::Device) {
        if let Some(loaded) = self.loaded.as_mut() {
            let effective_before_view = loaded.before_view.as_ref().unwrap_or(&loaded.after_view);
            loaded.viewport_bind_group = Self::create_viewport_bind_group(
                device,
                &self.viewport_bgl,
                &loaded.after_view,
                effective_before_view,
                &self.linear_sampler,
                &self.nearest_sampler,
                &self.viewport_uniform_buf,
                &self.display_lut_view,
                &self.proof_lut_view,
                &self.gamut_lut_view,
            );
            loaded.viewport_hdr_bind_group = Self::create_viewport_bind_group(
                device,
                &self.viewport_bgl,
                &loaded.after_view,
                effective_before_view,
                &self.linear_sampler,
                &self.nearest_sampler,
                &self.viewport_hdr_ubo,
                &self.display_lut_view,
                &self.proof_lut_view,
                &self.gamut_lut_view,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn create_viewport_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        after_view: &wgpu::TextureView,
        before_view: &wgpu::TextureView,
        linear_sampler: &wgpu::Sampler,
        nearest_sampler: &wgpu::Sampler,
        viewport_uniform_buf: &wgpu::Buffer,
        display_lut_view: &wgpu::TextureView,
        proof_lut_view: &wgpu::TextureView,
        gamut_lut_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rawr_viewport_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(after_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(before_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: viewport_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(display_lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(proof_lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(gamut_lut_view),
                },
            ],
        })
    }

    fn create_lut3d_texture(device: &wgpu::Device, label: &str, size: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: size,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_optics_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        base_view: &wgpu::TextureView,
        linear_sampler: &wgpu::Sampler,
        optics_uniform_buf: &wgpu::Buffer,
        spots_storage_buf: &wgpu::Buffer,
        pre_view: &wgpu::TextureView,
        optics_field_a_view: &wgpu::TextureView,
        optics_field_b_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rawr_optics_denoise_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(base_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: optics_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: spots_storage_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(pre_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(optics_field_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(optics_field_b_view),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_develop_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        pre_view: &wgpu::TextureView,
        detail_view: &wgpu::TextureView,
        curve_lut_view: &wgpu::TextureView,
        lut3d_view: &wgpu::TextureView,
        linear_sampler: &wgpu::Sampler,
        develop_uniform_buf: &wgpu::Buffer,
        mask_adjs_buf: &wgpu::Buffer,
        sub_masks_buf: &wgpu::Buffer,
        out_view: &wgpu::TextureView,
        ai_masks_view: &wgpu::TextureView,
        lens_blur_depth_view: &wgpu::TextureView,
        label: &str,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(pre_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(detail_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curve_lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(lut3d_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: develop_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: mask_adjs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: sub_masks_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(ai_masks_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(lens_blur_depth_view),
                },
            ],
        })
    }

    fn build_compute_pipeline(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        name: &str,
        src: &str,
    ) -> wgpu::ComputePipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{name}_wgsl")),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{name}_layout")),
            bind_group_layouts: &[Some(bgl)],
            immediate_size: 0,
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&format!("{name}_pipeline")),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    }

    fn build_viewport_pipeline(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
        src: &str,
    ) -> wgpu::RenderPipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rawr_viewport_wgsl"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rawr_viewport_layout"),
            bind_group_layouts: &[Some(bgl)],
            immediate_size: 0,
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rawr_viewport_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        })
    }
}

/// Zero-copy `egui_wgpu` paint callback drawing the GPU-resident image straight
/// into the active window render pass.
pub struct ViewportCallback {
    pub canvas_size_px: [f32; 2],
    pub pan_offset_px: [f32; 2],
    pub zoom_px_per_texel: f32,
    pub split_x: f32,
    pub compare_mode: CompareMode,
}

impl CallbackTrait for ViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(pipeline) = callback_resources.get_mut::<RawrGpuPipeline>() {
            pipeline.last_queue = Some(queue.clone());
            pipeline.compare_mode = self.compare_mode;
            if self.compare_mode != CompareMode::After {
                pipeline.ensure_before_texture(device, queue);
            }
            if let Some(loaded) = &pipeline.loaded {
                let mut color_flags = 0u32;
                if pipeline.has_display_icc_lut {
                    color_flags |= 1;
                }
                if pipeline.soft_proofing_enabled {
                    color_flags |= 2;
                }
                if pipeline.gamut_warning_enabled && pipeline.soft_proofing_enabled {
                    color_flags |= 4;
                }
                let uniforms = ViewportUniforms {
                    canvas_size: self.canvas_size_px,
                    image_size: [loaded.width as f32, loaded.height as f32],
                    pan_offset: self.pan_offset_px,
                    zoom: self.zoom_px_per_texel,
                    split_x: self.split_x,
                    compare_mode: self.compare_mode.as_u32(),
                    surface_mode: pipeline.surface_mode,
                    color_flags,
                    edr_max_linear: 0.0,
                };
                queue.write_buffer(
                    &pipeline.viewport_uniform_buf,
                    0,
                    bytemuck::bytes_of(&uniforms),
                );
            }
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        let Some(pipeline) = callback_resources.get::<RawrGpuPipeline>() else {
            return;
        };
        let Some(loaded) = &pipeline.loaded else {
            return;
        };

        render_pass.set_pipeline(&pipeline.viewport_pipeline);
        render_pass.set_bind_group(0, &loaded.viewport_bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

/// Headless GPU context for automated CI tests and CLI/batch export rendering.
pub struct HeadlessGpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub pipeline: RawrGpuPipeline,
}

impl HeadlessGpu {
    pub fn new() -> Result<Self, GpuError> {
        Self::with_lens_db(Arc::new(LensDatabase::with_builtin_profiles()))
    }

    pub fn with_lens_db(lens_db: Arc<LensDatabase>) -> Result<Self, GpuError> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::from_env().unwrap_or(desc.backends);
        let instance = wgpu::Instance::new(desc);
        let force_fallback = std::env::var_os("RAWR_FORCE_FALLBACK_ADAPTER")
            .is_some_and(|v| !v.is_empty() && v != "0");
        let adapter = if force_fallback {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                apply_limit_buckets: false,
            }))
        } else {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .or_else(|_| {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                    apply_limit_buckets: false,
                }))
            })
        }
        .map_err(|_| GpuError::NoAdapter)?;

        let info = adapter.get_info();
        let adapter_label = format!("{} ({:?})", info.name, info.backend);
        let adapter_limits = adapter.limits();
        let mut limits = wgpu::Limits::default().using_resolution(adapter_limits.clone());
        limits.max_buffer_size = adapter_limits.max_buffer_size;
        limits.max_storage_buffer_binding_size = limits
            .max_storage_buffer_binding_size
            .max(adapter_limits.max_storage_buffer_binding_size);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rawr_headless_device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;

        let mut pipeline =
            RawrGpuPipeline::new(&device, wgpu::TextureFormat::Bgra8UnormSrgb, adapter_label);
        pipeline.set_lens_db(lens_db);

        Ok(Self {
            device,
            queue,
            pipeline,
        })
    }
}

fn build_optics_pass_data(
    lens_db: &LensDatabase,
    width: u32,
    height: u32,
    recipe: &EditRecipe,
    metadata: &PhotoMetadata,
    spot_count: u32,
) -> (OpticsDenoiseUniforms, OpticsResolution) {
    let query = OpticsQuery::from_metadata(metadata);
    let resolution = lens_db.resolve_full(&query, width, height, &recipe.optics);
    let aspect = width as f32 / (height.max(1) as f32);
    let geom = geometry_inverse_homography(&recipe.geometry, aspect);

    let has_geom_warp = recipe.geometry.straighten_deg.abs() > 1e-3
        || recipe.geometry.perspective_v.abs() > 1e-3
        || recipe.geometry.perspective_h.abs() > 1e-3
        || recipe.geometry.perspective_aspect.abs() > 1e-3
        || (recipe.geometry.perspective_scale - 100.0).abs() > 1e-3;

    let mut flags = 0u32;
    if !resolution.field.is_identity {
        flags |= 1;
    }
    if resolution.field.has_tca {
        flags |= 2;
    }
    if resolution.field.has_vignette {
        flags |= 4;
    }
    if resolution.field.has_warp || has_geom_warp {
        flags |= 8;
    }

    let uniforms = OpticsDenoiseUniforms {
        width,
        height,
        spot_count,
        flags,
        distortion_abcd: resolution.manual.distortion_abcd,
        vignette_k123: resolution.manual.vignette_k123,
        tca_defringe: resolution.manual.tca_defringe,
        denoise: [
            recipe.detail.denoise_luma,
            recipe.detail.denoise_chroma,
            resolution.field.width as f32,
            resolution.field.height as f32,
        ],
        geom_r0: geom[0],
        geom_r1: geom[1],
        geom_r2: geom[2],
    };
    (uniforms, resolution)
}

fn upload_optics_field(
    queue: &wgpu::Queue,
    field_a_tex: &wgpu::Texture,
    field_b_tex: &wgpu::Texture,
    field: &OpticsField,
) {
    let extent = wgpu::Extent3d {
        width: field.width,
        height: field.height,
        depth_or_array_layers: 1,
    };
    let layout = wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(field.width * 16),
        rows_per_image: Some(field.height),
    };
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: field_a_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&field.field_a),
        layout,
        extent,
    );
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: field_b_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&field.field_b),
        layout,
        extent,
    );
}

fn build_curve_lut_rgba32f(tc: &ToneCurveSettings) -> Vec<f32> {
    let parametric = [
        tc.parametric_shadows,
        tc.parametric_darks,
        tc.parametric_lights,
        tc.parametric_highlights,
    ];
    let master = ToneCurveSettings::sample_channel_lut(&tc.master_points, Some(parametric));
    let red = ToneCurveSettings::sample_channel_lut(&tc.red_points, None);
    let green = ToneCurveSettings::sample_channel_lut(&tc.green_points, None);
    let blue = ToneCurveSettings::sample_channel_lut(&tc.blue_points, None);

    let mut data = Vec::with_capacity(256 * 4);
    for i in 0..256 {
        data.push(master[i]);
        data.push(red[i]);
        data.push(green[i]);
        data.push(blue[i]);
    }
    data
}

fn upload_curve_lut(queue: &wgpu::Queue, curve_lut_tex: &wgpu::Texture, data: &[f32]) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: curve_lut_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(256 * 16),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 256,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
}

fn pack_spots(spots: &[SpotPatch]) -> (u32, Vec<SpotGpu>) {
    let count = spots.len();
    let mut gpu = Vec::with_capacity(count.max(1));
    for sp in spots {
        gpu.push(SpotGpu {
            target_source: [sp.target[0], sp.target[1], sp.source[0], sp.source[1]],
            params: [
                sp.radius,
                sp.feather,
                sp.opacity,
                if sp.is_heal { 1.0 } else { 0.0 },
            ],
        });
    }
    if gpu.is_empty() {
        gpu.push(SpotGpu::zeroed());
    }
    (count as u32, gpu)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct UploadedRasterLayerKey {
    layer_id: String,
    width: u32,
    height: u32,
    alpha_ptr: usize,
    alpha_len: usize,
    alpha_hash: u64,
}

struct RasterLayerUpload<'a> {
    layer_id: &'a str,
    width: u32,
    height: u32,
    alpha_r8: &'a [u8],
}

/// Fast full-slice 64-bit FxHash over all bytes of a raster alpha mask so any localized
/// in-place pixel edit invalidates the GPU layer upload cache.
fn fast_alpha_fingerprint(bytes: &[u8]) -> u64 {
    const FX_K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let word = u64::from_le_bytes(chunk);
        h = (h.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        let word = u64::from_le_bytes(tail);
        h = (h.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

type PackedMasks<'a> = (
    u32,
    u32,
    [MaskAdjustGpu; MAX_LOCAL_MASKS],
    Vec<SubMaskGpu>,
    Vec<RasterLayerUpload<'a>>,
);

fn resample_alpha_r8_to_mask_dim(
    width: u32,
    height: u32,
    alpha_r8: &[u8],
) -> std::borrow::Cow<'_, [u8]> {
    let dst_dim = RASTER_MASK_DIM as usize;
    if width == RASTER_MASK_DIM && height == RASTER_MASK_DIM && alpha_r8.len() == dst_dim * dst_dim
    {
        return std::borrow::Cow::Borrowed(alpha_r8);
    }
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; dst_dim * dst_dim];
    if w == 0 || h == 0 || alpha_r8.len() < w * h {
        return std::borrow::Cow::Owned(out);
    }

    let inv_dst = 1.0 / (dst_dim as f32);
    let x_taps: Vec<(usize, usize, f32)> = (0..dst_dim)
        .map(|dx| {
            let sx = ((dx as f32 + 0.5) * inv_dst * (w as f32) - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let fx = sx - x0 as f32;
            (x0, x1, fx)
        })
        .collect();
    for dy in 0..dst_dim {
        let sy = ((dy as f32 + 0.5) * inv_dst * (h as f32) - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let fy = sy - y0 as f32;
        let row0 = &alpha_r8[y0 * w..(y0 + 1) * w];
        let row1 = &alpha_r8[y1 * w..(y1 + 1) * w];
        let dst_row = &mut out[dy * dst_dim..(dy + 1) * dst_dim];
        for (dst_px, &(x0, x1, fx)) in dst_row.iter_mut().zip(&x_taps) {
            let v00 = f32::from(row0[x0]);
            let v10 = f32::from(row0[x1]);
            let v01 = f32::from(row1[x0]);
            let v11 = f32::from(row1[x1]);
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            *dst_px = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
        }
    }
    std::borrow::Cow::Owned(out)
}

fn pack_masks(masks: &[LocalMask]) -> PackedMasks<'_> {
    let mask_count = masks.len().min(MAX_LOCAL_MASKS);
    let mut adjs = [MaskAdjustGpu::zeroed(); MAX_LOCAL_MASKS];
    let mut sub_masks = Vec::new();
    let mut raster_layers: Vec<RasterLayerUpload<'_>> = Vec::new();

    for (m_idx, mask) in masks.iter().take(mask_count).enumerate() {
        let sub_offset = sub_masks.len() as u32;

        for (sub_idx, sm) in mask.sub_masks.iter().enumerate() {
            let inv_flag = if mask.is_submask_inverted(sub_idx) {
                2u32
            } else {
                0u32
            };
            match sm {
                SubMask::LinearGradient { start, end, op } => {
                    sub_masks.push(SubMaskGpu {
                        header: [0, op.as_u32(), m_idx as u32, inv_flag],
                        p0: [start[0], start[1], end[0], end[1]],
                        p1: [0.0; 4],
                    });
                }
                SubMask::RadialGradient {
                    center,
                    radius,
                    angle_rad,
                    feather,
                    invert_inner,
                    op,
                } => {
                    sub_masks.push(SubMaskGpu {
                        header: [
                            1,
                            op.as_u32(),
                            m_idx as u32,
                            u32::from(*invert_inner) | inv_flag,
                        ],
                        p0: [center[0], center[1], radius[0], radius[1]],
                        p1: [*angle_rad, *feather, 0.0, 0.0],
                    });
                }
                SubMask::Brush {
                    dabs,
                    auto_mask,
                    op,
                } => {
                    let flags = u32::from(*auto_mask) | inv_flag;
                    for dab in dabs {
                        sub_masks.push(SubMaskGpu {
                            header: [2, op.as_u32(), m_idx as u32, flags],
                            p0: [dab.pos[0], dab.pos[1], dab.radius, dab.feather],
                            p1: [dab.flow, 0.0, 0.0, 0.0],
                        });
                    }
                }
                SubMask::LuminanceRange {
                    min_luma,
                    max_luma,
                    feather,
                    op,
                } => {
                    sub_masks.push(SubMaskGpu {
                        header: [3, op.as_u32(), m_idx as u32, inv_flag],
                        p0: [*min_luma, *max_luma, *feather, 0.0],
                        p1: [0.0; 4],
                    });
                }
                SubMask::ColorRange {
                    target_lab,
                    tolerance,
                    feather,
                    op,
                } => {
                    sub_masks.push(SubMaskGpu {
                        header: [4, op.as_u32(), m_idx as u32, inv_flag],
                        p0: [target_lab[0], target_lab[1], target_lab[2], *tolerance],
                        p1: [*feather, 0.0, 0.0, 0.0],
                    });
                }
                SubMask::Raster {
                    width,
                    height,
                    alpha_r8,
                    op,
                    ..
                } => {
                    if raster_layers.len() < MAX_RASTER_MASK_LAYERS as usize
                        && *width > 0
                        && *height > 0
                        && alpha_r8.len() >= (*width as usize) * (*height as usize)
                    {
                        let layer_idx = raster_layers.len() as u32;
                        let expand = mask.raster_expand.clamp(-1.0, 1.0);
                        let feather = mask.raster_feather.clamp(0.0, 1.0);
                        raster_layers.push(RasterLayerUpload {
                            layer_id: mask.id.as_str(),
                            width: *width,
                            height: *height,
                            alpha_r8: alpha_r8.as_slice(),
                        });
                        sub_masks.push(SubMaskGpu {
                            header: [5, op.as_u32(), m_idx as u32, (layer_idx << 8) | inv_flag],
                            p0: [0.0, 0.0, expand, feather],
                            p1: [0.0; 4],
                        });
                    }
                }
            }
        }

        let sub_count = (sub_masks.len() as u32) - sub_offset;
        let a = &mask.adjustments;
        adjs[m_idx] = MaskAdjustGpu {
            header: [
                u32::from(mask.enabled),
                u32::from(mask.inverted),
                sub_offset,
                sub_count,
            ],
            adj0: [mask.opacity, a.exposure, a.contrast, a.highlights],
            adj1: [a.shadows, a.temperature, a.tint, a.saturation],
            adj2: [a.clarity, a.sharpness, a.texture, a.skin_smooth],
            adj3: [a.sharpen, a.denoise, a.curve_midtone, a.hue_shift],
            adj4: [a.whites, a.blacks, a.dehaze, 0.0],
        };
    }

    let submask_count = sub_masks.len() as u32;
    if sub_masks.is_empty() {
        sub_masks.push(SubMaskGpu::zeroed());
    }
    (
        mask_count as u32,
        submask_count,
        adjs,
        sub_masks,
        raster_layers,
    )
}

fn pack_cfa_uniform(cfa: &CfaPattern) -> (u32, u32, [[u32; 4]; 9]) {
    let mut packed = [[0u32; 4]; 9];
    match cfa {
        CfaPattern::Bayer2x2(p) => {
            packed[0] = [p[0] as u32, p[1] as u32, p[2] as u32, p[3] as u32];
            (0, 2, packed)
        }
        CfaPattern::XTrans6x6(p) if p.len() == 36 => {
            for (i, &c) in p.iter().enumerate() {
                packed[i / 4][i % 4] = c as u32;
            }
            (1, 6, packed)
        }
        _ => {
            packed[0] = [0, 1, 1, 2];
            (0, 2, packed)
        }
    }
}

fn locate_shaders_dir() -> Option<PathBuf> {
    let cwd = std::env::current_dir().ok()?;
    let direct = cwd.join("shaders");
    if direct.is_dir() {
        return Some(direct);
    }
    let parent = cwd.parent()?.parent()?.join("shaders");
    if parent.is_dir() {
        return Some(parent);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::{LocalAdjustments, MaskCombineOp};
    use rawr_decode::generate_synthetic_bayer_raw;

    #[test]
    fn headless_gpu_rcd_demosaic_and_histogram() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        let raw = generate_synthetic_bayer_raw(512, 340);
        let neutral = EditRecipe::default();
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &raw,
            &neutral,
            OverlayOptions::default(),
        );
        assert!(gpu.pipeline.poll_histogram(&gpu.device, true));

        let hist = gpu.pipeline.histogram().clone();
        assert_eq!(hist.total_pixels, 512 * 340);
        let luma_sum: u64 = hist.luma.iter().map(|&v| u64::from(v)).sum();
        assert_eq!(luma_sum, 512 * 340, "every pixel must land in a luma bin");

        // Sample middle of the neutral EV step wedge (y ~ 59% height, x ~ 64% -> ~0 EV 18% gray)
        let mid_neutral = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 328, 200)
            .expect("should read back mid-gray pixel");
        assert!(
            (mid_neutral[0] - mid_neutral[1]).abs() < 0.03
                && (mid_neutral[1] - mid_neutral[2]).abs() < 0.03,
            "neutral step wedge should stay color-neutral after RCD demosaic + WB + AgX: {mid_neutral:?}"
        );

        // Increase exposure by +1.5 EV and confirm pixel brightens cleanly
        let brighter = EditRecipe {
            exposure: 1.5,
            ..Default::default()
        };
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &brighter,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let mid_bright = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 328, 200)
            .expect("should read back brightened pixel");
        assert!(
            mid_bright[1] > mid_neutral[1] + 0.10,
            "exposure +1.5 EV should lift luminance significantly: {mid_neutral:?} -> {mid_bright:?}"
        );
    }

    #[test]
    fn headless_gpu_multiscale_hsl_bw_and_curve() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        let raw = generate_synthetic_bayer_raw(256, 170);
        let neutral = EditRecipe::default();
        assert!(
            !gpu.pipeline.has_full_ai_masks_texture(),
            "ai_masks_tex must stay a 1x1x16 placeholder until a raster mask is uploaded"
        );
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &raw,
            &neutral,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(
            !gpu.pipeline.has_full_ai_masks_texture(),
            "neutral develop without raster masks must not eagerly allocate 16 MB ai_masks_tex"
        );

        // Shadow region on left of neutral EV ramp (u=0.15 -> -3.45 EV, v=0.59)
        let shadow_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 38, 100)
            .expect("shadow baseline");
        // Bright highlight region in solar sky (u=0.72, v=0.28)
        let highlight_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 184, 48)
            .expect("highlight baseline");
        // Mid-gray baseline (u=0.64, v=0.59)
        let mid_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
            .expect("mid baseline");

        // 1. Multi-scale Shadows +80, Highlights -80, Clarity +50
        let tone_recipe = EditRecipe {
            shadows: 80.0,
            highlights: -80.0,
            clarity: 50.0,
            ..Default::default()
        };
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &tone_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let shadow_lifted = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 38, 100)
            .expect("shadow lifted");
        let highlight_pulled = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 184, 48)
            .expect("highlight pulled");
        assert!(
            shadow_lifted[1] > shadow_base[1] + 0.04,
            "shadows +80 should lift dark tones: {shadow_base:?} -> {shadow_lifted:?}"
        );
        assert!(
            highlight_pulled[1] < highlight_base[1] - 0.02,
            "highlights -80 should recover bright sky: {highlight_base:?} -> {highlight_pulled:?}"
        );

        // 2. B&W mode makes RGB channels equal (R == G == B) on colorful swatch (orange swatch, bottom row col 0: u~0.06, v~0.91)
        let mut bw_recipe = EditRecipe::default();
        bw_recipe.bw.enabled = true;
        bw_recipe.bw.mix[0] = 35.0; // boost red channel luminance in B&W
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &bw_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let bw_px = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 16, 152)
            .expect("bw color swatch pixel");
        assert!(
            (bw_px[0] - bw_px[1]).abs() < 0.006 && (bw_px[1] - bw_px[2]).abs() < 0.006,
            "B&W mode must produce neutral R==G==B output on saturated color swatch: {bw_px:?}"
        );

        // 3. Tone Curve LUT lifts midtones cleanly
        let mut curve_recipe = EditRecipe::default();
        curve_recipe.tone_curve.master_points = vec![[0.0, 0.0], [0.5, 0.78], [1.0, 1.0]];
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &curve_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let mid_curved = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
            .expect("curved mid-gray");
        assert!(
            mid_curved[1] > mid_base[1] + 0.15,
            "lifted master tone curve LUT should brighten mid-gray significantly: {mid_base:?} -> {mid_curved:?}"
        );

        // 4. Creative 3D LUT upload & blending
        let mut warm_lut = Lut3D::identity();
        for rgb in &mut warm_lut.data {
            rgb[0] = (rgb[0] * 1.15).min(1.0);
            rgb[2] *= 0.65;
        }
        gpu.pipeline
            .set_cube_lut(&gpu.device, &gpu.queue, Some(&warm_lut));
        assert!(gpu.pipeline.has_cube_lut());
        let lut_recipe = EditRecipe {
            lut_strength: 100.0,
            ..Default::default()
        };
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &lut_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let mid_lut = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
            .expect("lut mid-gray");
        assert!(
            mid_lut[0] > mid_lut[2] + 0.10,
            "warm 3D LUT should shift neutral gray warmer (R > B): {mid_lut:?}"
        );
        gpu.pipeline.set_cube_lut(&gpu.device, &gpu.queue, None);
        assert!(!gpu.pipeline.has_cube_lut());
    }

    #[test]
    fn headless_gpu_local_mask_linear_gradient() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        let raw = generate_synthetic_bayer_raw(256, 170);
        let neutral = EditRecipe::default();
        assert!(
            !gpu.pipeline.has_full_ai_masks_texture(),
            "ai_masks_tex must stay a 1x1x16 placeholder until a raster mask is uploaded"
        );
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &raw,
            &neutral,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(
            !gpu.pipeline.has_full_ai_masks_texture(),
            "neutral develop without raster masks must not eagerly allocate 16 MB ai_masks_tex"
        );

        // Left side (x=26 -> u~0.10, y=100 -> neutral EV ramp) and right side (x=204 -> u~0.80, y=100)
        let left_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 26, 100)
            .expect("left baseline");
        let right_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 204, 100)
            .expect("right baseline");

        // Linear Gradient mask from x=0.0 to x=0.5 with +2.0 EV local exposure
        let mut masked_recipe = EditRecipe::default();
        masked_recipe.masks.push(LocalMask {
            id: "grad_1".to_owned(),
            name: "Left Brighten".to_owned(),
            enabled: true,
            inverted: false,
            opacity: 1.0,
            sub_masks: vec![SubMask::LinearGradient {
                start: [0.0, 0.5],
                end: [0.5, 0.5],
                op: MaskCombineOp::Add,
            }],
            adjustments: LocalAdjustments {
                exposure: 2.0,
                ..Default::default()
            },
            ..Default::default()
        });

        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &masked_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(
            !gpu.pipeline.has_full_ai_masks_texture(),
            "vector gradient mask must not allocate full 1024x1024x16 ai_masks_tex"
        );

        let left_masked = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 26, 100)
            .expect("left masked");
        let right_masked = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 204, 100)
            .expect("right masked");

        assert!(
            left_masked[1] > left_base[1] + 0.12,
            "left side inside +2 EV gradient should brighten significantly: {left_base:?} -> {left_masked:?}"
        );
        assert!(
            (right_masked[1] - right_base[1]).abs() < 0.01,
            "right side outside gradient must stay near baseline: {right_base:?} -> {right_masked:?}"
        );
    }

    #[test]
    fn headless_gpu_spot_heal_and_full_readback() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        let raw = generate_synthetic_bayer_raw(256, 170);

        // Baseline full readback without spots
        let (bw, bh, base_px) = gpu
            .pipeline
            .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &EditRecipe::default())
            .expect("baseline full readback should succeed");
        assert_eq!((bw, bh), (256, 170));
        assert_eq!(base_px.len(), 256 * 170 * 4);

        // Clone bright right ramp region (u=0.85, v=0.59) onto dark left ramp region (u=0.12, v=0.59)
        let mut spot_recipe = EditRecipe::default();
        spot_recipe.spots.push(SpotPatch {
            id: "spot_1".to_owned(),
            target: [0.12, 0.59],
            source: [0.85, 0.59],
            radius: 0.06,
            feather: 0.25,
            opacity: 1.0,
            is_heal: false,
        });

        let (w, h, pixels) = gpu
            .pipeline
            .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &spot_recipe)
            .expect("spot-patched full readback should succeed");
        assert_eq!((w, h), (256, 170));
        assert_eq!(pixels.len(), 256 * 170 * 4);

        // Verify valid non-zero content and opaque alpha
        let max_g = pixels.iter().skip(1).step_by(4).copied().max().unwrap_or(0);
        let sum_g: u64 = pixels
            .iter()
            .skip(1)
            .step_by(4)
            .map(|&v| u64::from(v))
            .sum();
        let mean_g = sum_g / (256 * 170);
        assert!(
            max_g > 30_000,
            "image should have bright highlights: max_g={max_g}"
        );
        assert!(
            mean_g > 5_000,
            "image should have non-zero midtone content: mean_g={mean_g}"
        );
        assert_eq!(pixels[3], 65535, "alpha channel should be opaque 65535");

        // Verify target spot pixel brightened significantly after spot patch
        let tx = (0.12 * 256.0) as usize;
        let ty = (0.59 * 170.0) as usize;
        let idx = (ty * 256 + tx) * 4;
        assert!(
            pixels[idx + 1] > base_px[idx + 1].saturating_add(10_000),
            "spot patch should replace dark target pixel with bright source: {} -> {}",
            base_px[idx + 1],
            pixels[idx + 1]
        );

        // Verify seamless Heal mode (is_heal = true), DCP matrix override, and shader hot-reload
        let mut heal_recipe = EditRecipe::default();
        heal_recipe.spots.push(SpotPatch {
            id: "heal_1".to_owned(),
            target: [0.12, 0.59],
            source: [0.85, 0.59],
            radius: 0.05,
            feather: 0.4,
            opacity: 1.0,
            is_heal: true,
        });
        gpu.pipeline
            .reload_shaders_from_disk(&gpu.device)
            .expect("reloading all 6 WGSL shaders from disk should succeed");
        gpu.pipeline
            .set_dcp_matrix(&gpu.device, &gpu.queue, Some(Mat3::IDENTITY));
        let (hw, hh, heal_px) = gpu
            .pipeline
            .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &heal_recipe)
            .expect("heal full readback should succeed");
        assert_eq!((hw, hh), (256, 170));
        assert_eq!(heal_px.len(), 256 * 170 * 4);
        gpu.pipeline.set_dcp_matrix(&gpu.device, &gpu.queue, None);
    }

    #[test]
    fn headless_gpu_raster_ai_mask_brightens_masked_region() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        let raw = generate_synthetic_bayer_raw(256, 170);
        let neutral = EditRecipe::default();
        assert!(
            !gpu.pipeline.has_full_ai_masks_texture(),
            "ai_masks_tex must stay a 1x1x16 placeholder until a raster mask is uploaded"
        );
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &raw,
            &neutral,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(
            !gpu.pipeline.has_full_ai_masks_texture(),
            "neutral develop without raster masks must not eagerly allocate 16 MB ai_masks_tex"
        );

        // Top half pixel (y=34, u=0.5, v=0.2) and bottom half pixel (y=136, u=0.5, v=0.8)
        let top_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 34)
            .expect("top baseline");
        let bot_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 136)
            .expect("bottom baseline");

        // Build a 128x128 raster AI mask (top half = 255, bottom half = 0) to also test resampling
        let mw = 128u32;
        let mh = 128u32;
        let mut alpha_r8 = vec![0u8; (mw * mh) as usize];
        for y in 0..(mh / 2) {
            for x in 0..mw {
                alpha_r8[(y * mw + x) as usize] = 255;
            }
        }

        let mut masked_recipe = EditRecipe::default();
        masked_recipe.masks.push(LocalMask {
            id: "ai_sky_1".to_owned(),
            name: "AI Sky".to_owned(),
            enabled: true,
            inverted: false,
            opacity: 1.0,
            sub_masks: vec![SubMask::Raster {
                label: "Sky".to_owned(),
                width: mw,
                height: mh,
                alpha_r8,
                op: MaskCombineOp::Add,
                source: None,
            }],
            adjustments: LocalAdjustments {
                exposure: 2.0,
                ..Default::default()
            },
            ..Default::default()
        });

        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &masked_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(
            gpu.pipeline.has_full_ai_masks_texture(),
            "uploading a raster AI mask must lazily allocate full 1024x1024x16 ai_masks_tex"
        );

        let top_masked = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 34)
            .expect("top masked");
        let bot_masked = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 136)
            .expect("bottom masked");

        assert!(
            top_masked[1] > top_base[1] + 0.12,
            "top half inside +2.0 EV raster AI mask should brighten significantly: {top_base:?} -> {top_masked:?}"
        );
        assert!(
            (bot_masked[1] - bot_base[1]).abs() < 0.01,
            "bottom half outside raster AI mask must stay unchanged: {bot_base:?} -> {bot_masked:?}"
        );
    }

    #[test]
    fn headless_gpu_raster_mask_localized_edit_invalidates_cache_and_feather_expand_skips_reupload()
    {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // Uniform 18% linear Rec.2020 mid-gray 256x256 image so single-texel mask changes at
        // the center produce an unambiguous brightness change.
        let w = 256u32;
        let h = 256u32;
        let gray_f16 = half::f16::from_f32(0.18).to_bits();
        let one_f16 = half::f16::from_f32(1.0).to_bits();
        let mut rgba_f16 = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            rgba_f16.extend_from_slice(&[gray_f16, gray_f16, gray_f16, one_f16]);
        }
        let img = DecodedImage {
            width: w,
            height: h,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata: PhotoMetadata::default(),
        };

        let dim = RASTER_MASK_DIM as usize;
        let alpha_r8 = vec![0u8; dim * dim];
        let mut recipe = EditRecipe::default();
        recipe.masks.push(LocalMask {
            id: "ai_edit_test".to_owned(),
            name: "Localized Edit".to_owned(),
            enabled: true,
            inverted: false,
            opacity: 1.0,
            raster_feather: 0.0,
            raster_expand: 0.0,
            sub_masks: vec![SubMask::Raster {
                label: "Edit".to_owned(),
                width: RASTER_MASK_DIM,
                height: RASTER_MASK_DIM,
                alpha_r8,
                op: MaskCombineOp::Add,
                source: None,
            }],
            adjustments: LocalAdjustments {
                exposure: 3.0,
                ..Default::default()
            },
            ..Default::default()
        });

        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert_eq!(
            gpu.pipeline.raster_mask_upload_count(),
            1,
            "initial raster mask should upload exactly once"
        );
        let center_before = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 128)
            .expect("center before edit");

        // Changing feather/expand is evaluated purely on the GPU and must NOT trigger re-upload.
        recipe.masks[0].raster_feather = 0.5;
        recipe.masks[0].raster_expand = 0.35;
        gpu.pipeline
            .update_develop(&gpu.device, &gpu.queue, &recipe, OverlayOptions::default());
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert_eq!(
            gpu.pipeline.raster_mask_upload_count(),
            1,
            "changing raster_feather/raster_expand must not trigger redundant GPU re-upload"
        );

        // Reset feather/expand and mutate a single localized pixel in the middle of the 1024x1024
        // mask IN-PLACE (keeping alpha_ptr and alpha_len identical). Pixel (128, 128) on a 256x256
        // image maps to uv=(128.5/256, 128.5/256) => bilinear center (513.5, 513.5) in 1024x1024.
        recipe.masks[0].raster_feather = 0.0;
        recipe.masks[0].raster_expand = 0.0;
        let target_idx = 513 * dim + 513;
        if let SubMask::Raster { alpha_r8, .. } = &mut recipe.masks[0].sub_masks[0] {
            let ptr_before = alpha_r8.as_ptr();
            let hash_before = fast_alpha_fingerprint(alpha_r8);
            alpha_r8[target_idx] = 255;
            assert_eq!(alpha_r8.as_ptr(), ptr_before, "edit must happen in-place");
            assert_ne!(
                fast_alpha_fingerprint(alpha_r8),
                hash_before,
                "full-slice fingerprint must detect single-pixel edit in middle of 1024x1024 mask"
            );
        } else {
            panic!("expected SubMask::Raster");
        }

        gpu.pipeline
            .update_develop(&gpu.device, &gpu.queue, &recipe, OverlayOptions::default());
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert_eq!(
            gpu.pipeline.raster_mask_upload_count(),
            2,
            "localized in-place pixel edit must invalidate upload cache and re-upload"
        );

        let center_after = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 128)
            .expect("center after edit");
        assert!(
            center_after[1] > center_before[1] + 0.05,
            "single localized mask pixel edit must brighten center pixel on GPU: {center_before:?} -> {center_after:?}"
        );
    }

    #[test]
    fn headless_gpu_display_icc_and_soft_proof_viewport_pass() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        let raw = generate_synthetic_bayer_raw(128, 96);
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &raw,
            &EditRecipe::default(),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        assert!(!gpu.pipeline.has_display_icc_lut());
        assert!(!gpu.pipeline.is_soft_proofing());
        assert!(!gpu.pipeline.is_gamut_warning());

        // Install Display P3 ICC LUT and a soft-proof + gamut warning LUT
        let p3_icc = rawr_color::OutputColorSpace::DisplayP3
            .encode_icc_bytes()
            .expect("Display P3 ICC encode");
        let display_lut =
            rawr_color::build_display_lut_from_icc(&p3_icc, 17).expect("build display LUT");
        let proof = rawr_color::build_soft_proof_for_space(rawr_color::OutputColorSpace::Srgb, 17)
            .expect("build soft proof LUT");

        gpu.pipeline
            .set_display_icc_lut(&gpu.device, &gpu.queue, Some(&display_lut));
        assert!(gpu.pipeline.has_display_icc_lut());

        gpu.pipeline
            .set_soft_proof(&gpu.device, &gpu.queue, Some(&proof), true);
        assert!(gpu.pipeline.is_soft_proofing());
        assert!(gpu.pipeline.is_gamut_warning());

        // Execute an offscreen viewport render pass to validate all 8 viewport bindings in wgpu
        let rt = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_test_viewport_rt"),
            size: wgpu::Extent3d {
                width: 128,
                height: 96,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let rt_view = rt.create_view(&wgpu::TextureViewDescriptor::default());

        let uniforms = ViewportUniforms {
            canvas_size: [128.0, 96.0],
            image_size: [128.0, 96.0],
            pan_offset: [0.0, 0.0],
            zoom: 1.0,
            split_x: 0.5,
            compare_mode: CompareMode::After.as_u32(),
            surface_mode: gpu.pipeline.surface_mode,
            color_flags: 1 | 2 | 4,
            edr_max_linear: 0.0,
        };
        gpu.queue.write_buffer(
            &gpu.pipeline.viewport_uniform_buf,
            0,
            bytemuck::bytes_of(&uniforms),
        );

        let loaded = gpu.pipeline.loaded.as_ref().expect("image loaded");
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rawr_test_viewport_encoder"),
            });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rawr_test_viewport_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &rt_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&gpu.pipeline.viewport_pipeline);
            rpass.set_bind_group(0, &loaded.viewport_bind_group, &[]);
            rpass.draw(0..3, 0..1);
        }
        gpu.queue.submit(Some(encoder.finish()));
        let _ = gpu.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });

        // Toggle gamut warning & clear LUTs cleanly
        gpu.pipeline.set_gamut_warning(false);
        assert!(!gpu.pipeline.is_gamut_warning());
        gpu.pipeline
            .set_soft_proof(&gpu.device, &gpu.queue, None, false);
        assert!(!gpu.pipeline.is_soft_proofing());
        gpu.pipeline
            .set_display_icc_lut(&gpu.device, &gpu.queue, None);
        assert!(!gpu.pipeline.has_display_icc_lut());
    }

    #[test]
    fn headless_gpu_lensfun_2d_field_applies_vignette_and_distortion_correction() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        let mut raw = generate_synthetic_bayer_raw(256, 170);
        raw.metadata.make = "Canon".to_owned();
        raw.metadata.model = "Canon EOS 5D Mark IV".to_owned();
        raw.metadata.lens = Some("Canon EF 24-70mm f/2.8L II USM".to_owned());
        raw.metadata.focal_length_mm = Some(24.0);
        raw.metadata.aperture = Some(2.8);
        raw.metadata.is_raw = true;

        // 1. Render with Auto Lens Profile OFF
        let mut off_recipe = EditRecipe::default();
        off_recipe.optics.enable_lens_profile = false;
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &raw,
            &off_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let corner_off = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 4, 4)
            .expect("corner off");

        // 2. Render with Auto Lens Profile ON (full Lensfun DB + 2D GPU optics field)
        let on_recipe = EditRecipe::default();
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &on_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(gpu.pipeline.last_optics_info().matched);
        let corner_on = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 4, 4)
            .expect("corner on");

        assert!(
            corner_on[1] > corner_off[1] + 0.01,
            "Lensfun 2D vignetting field should brighten image corner: off={corner_off:?} -> on={corner_on:?}"
        );
    }

    fn make_synthetic_linear_image(
        width: u32,
        height: u32,
        pixel_fn: impl Fn(u32, u32) -> [f32; 3],
    ) -> DecodedImage {
        let mut rgba_f16 = Vec::with_capacity((width as usize) * (height as usize) * 4);
        let one = half::f16::from_f32(1.0).to_bits();
        for y in 0..height {
            for x in 0..width {
                let rgb = pixel_fn(x, y);
                rgba_f16.push(half::f16::from_f32(rgb[0]).to_bits());
                rgba_f16.push(half::f16::from_f32(rgb[1]).to_bits());
                rgba_f16.push(half::f16::from_f32(rgb[2]).to_bits());
                rgba_f16.push(one);
            }
        }
        DecodedImage {
            width,
            height,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata: PhotoMetadata::default(),
        }
    }

    #[test]
    fn headless_gpu_point_color_shifts_target_hue_only() {
        assert_eq!(std::mem::size_of::<DevelopUniforms>(), 896);
        assert_eq!(std::mem::size_of::<MaskAdjustGpu>(), 96);

        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // Synthetic Bayer chart has Moderate Red at bottom-row col 2 (x=77, y=155)
        // and Purplish Blue at bottom-row col 1 (x=46, y=155).
        let raw = generate_synthetic_bayer_raw(256, 170);
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &raw,
            &EditRecipe::default(),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let red_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 77, 155)
            .expect("red swatch baseline");
        let blue_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 46, 155)
            .expect("blue swatch baseline");

        // Target Red (OKLCH ~27 deg) and rotate hue strongly toward green/yellow (+65)
        let mut pc_recipe = EditRecipe::default();
        pc_recipe.point_colors.push(rawr_core::PointColorSwatch {
            enabled: true,
            src_hue_deg: 27.0,
            src_sat: 0.70,
            src_luma: 0.55,
            hue_shift: 65.0,
            sat_shift: 10.0,
            luma_shift: 0.0,
            range: 45.0,
            visualize_range: false,
        });

        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &pc_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let red_shifted = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 77, 155)
            .expect("red swatch shifted");
        let blue_after = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 46, 155)
            .expect("blue swatch after");

        assert!(
            red_shifted[1] > red_base[1] + 0.10 && red_shifted[0] < red_base[0] - 0.06,
            "target red swatch should shift strongly toward yellow/green: {red_base:?} -> {red_shifted:?}"
        );
        assert!(
            (blue_after[0] - blue_base[0]).abs() < 0.015
                && (blue_after[1] - blue_base[1]).abs() < 0.015
                && (blue_after[2] - blue_base[2]).abs() < 0.015,
            "unrelated blue swatch must stay untouched: {blue_base:?} -> {blue_after:?}"
        );

        // Verify Point Color range visualizer desaturates non-matching blue while keeping target vivid
        pc_recipe.point_colors[0].visualize_range = true;
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &pc_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let red_viz = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 77, 155)
            .expect("red viz");
        let blue_viz = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 46, 155)
            .expect("blue viz");
        let red_chroma = (red_viz[0] - red_viz[1])
            .abs()
            .max((red_viz[1] - red_viz[2]).abs());
        let blue_chroma = (blue_viz[0] - blue_viz[1])
            .abs()
            .max((blue_viz[1] - blue_viz[2]).abs());
        assert!(
            red_chroma > 0.10 && blue_chroma < 0.02,
            "range visualizer should keep target vivid and desaturate non-matching pixels: red={red_viz:?} blue={blue_viz:?}"
        );
    }

    #[test]
    fn headless_gpu_lens_blur_depth_map_blurs_out_of_focus_region() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // Crisp 2px alternating bright/dark vertical stripes across the entire 128x128 frame
        let img = make_synthetic_linear_image(128, 128, |x, _y| {
            if (x / 2).is_multiple_of(2) {
                [0.85, 0.85, 0.85]
            } else {
                [0.02, 0.02, 0.02]
            }
        });

        let neutral = EditRecipe::default();
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &neutral,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(!gpu.pipeline.has_lens_blur_depth_map());

        // Upload a 128x128 R8 depth map: left half = 255 (near/in-focus), right half = 0 (far/blurry)
        let mut depth_r8 = vec![0u8; 128 * 128];
        for y in 0..128usize {
            for x in 0..64usize {
                depth_r8[y * 128 + x] = 255;
            }
        }
        gpu.pipeline
            .set_lens_blur_depth_map(&gpu.device, &gpu.queue, 128, 128, &depth_r8);
        assert!(gpu.pipeline.has_lens_blur_depth_map());

        let mut lb_recipe = EditRecipe {
            lens_blur: rawr_core::LensBlurSettings {
                enabled: true,
                blur_amount: 85.0,
                focal_depth: 1.0,
                focal_range: 0.15,
                bokeh_boost: 30.0,
                blade_count: 7,
                visualize_depth: false,
            },
            ..Default::default()
        };
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &lb_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        // Compare bright stripe (x % 4 == 0) vs dark stripe (x % 4 == 2) in left (in-focus) vs right (out-of-focus)
        let left_bright = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 24, 64)
            .expect("left bright");
        let left_dark = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 26, 64)
            .expect("left dark");
        let right_bright = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 64)
            .expect("right bright");
        let right_dark = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 98, 64)
            .expect("right dark");

        let left_contrast = (left_bright[1] - left_dark[1]).abs();
        let right_contrast = (right_bright[1] - right_dark[1]).abs();

        assert!(
            left_contrast > 0.45,
            "in-focus left half must preserve crisp stripe contrast: {left_bright:?} vs {left_dark:?}"
        );
        assert!(
            right_contrast < left_contrast * 0.35,
            "out-of-focus right half must blur stripes strongly: left_contrast={left_contrast:.3}, right_contrast={right_contrast:.3} ({right_bright:?} vs {right_dark:?})"
        );

        // Depth visualizer: in-focus left half should be near-white focal band, far right half cool blue
        lb_recipe.lens_blur.visualize_depth = true;
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &lb_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let viz_focal = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 24, 64)
            .expect("viz focal");
        let viz_far = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 64)
            .expect("viz far");
        assert!(
            viz_focal[0] > 0.85 && viz_focal[1] > 0.85 && viz_focal[2] > 0.85,
            "focal plane band should render crisp white: {viz_focal:?}"
        );
        assert!(
            viz_far[2] > viz_far[0] + 0.3,
            "far region should render cool blue: {viz_far:?}"
        );

        // Clear depth map cleanly
        gpu.pipeline
            .clear_lens_blur_depth_map(&gpu.device, &gpu.queue);
        assert!(!gpu.pipeline.has_lens_blur_depth_map());
    }

    #[test]
    fn headless_gpu_red_eye_desaturates_red_spot() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // 128x128 synthetic image: neutral mid-gray background with a bright red pupil disc at (0.5, 0.5)
        // and a second control red disc at (0.2, 0.2) outside the red-eye patch.
        let img = make_synthetic_linear_image(128, 128, |x, y| {
            let u = (x as f32 + 0.5) / 128.0;
            let v = (y as f32 + 0.5) / 128.0;
            let d_target = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
            let d_ctrl = ((u - 0.2).powi(2) + (v - 0.2).powi(2)).sqrt();
            if d_target < 0.04 || d_ctrl < 0.04 {
                [0.65, 0.06, 0.06]
            } else {
                [0.45, 0.45, 0.45]
            }
        });

        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &EditRecipe::default(),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let target_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 64)
            .expect("target red spot baseline");
        let ctrl_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 25, 25)
            .expect("control red spot baseline");
        let sclera_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 70, 64)
            .expect("neutral surround baseline");

        assert!(
            target_base[0] > target_base[1] + 0.30,
            "baseline target must be strongly red: {target_base:?}"
        );

        let mut re_recipe = EditRecipe::default();
        re_recipe.red_eyes.push(rawr_core::RedEyePatch {
            center: [0.5, 0.5],
            radius: 0.08,
            pupil_darken: 70.0,
        });

        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &re_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let target_fixed = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 64)
            .expect("target red spot fixed");
        let ctrl_after = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 25, 25)
            .expect("control red spot after");
        let sclera_after = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 70, 64)
            .expect("neutral surround inside circle after");

        assert!(
            (target_fixed[0] - target_fixed[1]).abs() < 0.03
                && (target_fixed[1] - target_fixed[2]).abs() < 0.03,
            "red-eye removal must desaturate red pupil to neutral gray: {target_base:?} -> {target_fixed:?}"
        );
        assert!(
            target_fixed[0] < target_base[0] - 0.30 && target_fixed[1] < target_base[1],
            "red-eye removal must darken the pupil: {target_base:?} -> {target_fixed:?}"
        );
        assert!(
            (ctrl_after[0] - ctrl_base[0]).abs() < 0.01
                && (ctrl_after[1] - ctrl_base[1]).abs() < 0.01,
            "red spot outside red-eye patch must remain unchanged: {ctrl_base:?} -> {ctrl_after:?}"
        );
        assert!(
            (sclera_after[0] - sclera_base[0]).abs() < 0.01
                && (sclera_after[1] - sclera_base[1]).abs() < 0.01,
            "neutral surround pixels inside patch circle must remain untouched: {sclera_base:?} -> {sclera_after:?}"
        );
    }

    #[test]
    fn headless_gpu_local_mask_adj3_and_hdr_headroom() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // Top half: specular HDR highlight [3.5, 3.5, 3.5]; bottom half: red midtone [0.35, 0.08, 0.08]
        let img = make_synthetic_linear_image(128, 128, |_x, y| {
            if y < 64 {
                [3.5, 3.5, 3.5]
            } else {
                [0.35, 0.08, 0.08]
            }
        });

        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &EditRecipe::default(),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let hi_sdr = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 32)
            .expect("sdr specular");
        let mid_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 118)
            .expect("midtone base");
        assert!(
            hi_sdr[0] <= 1.001,
            "SDR specular must stay <= 1.0: {hi_sdr:?}"
        );

        // Enable HDR edit headroom + local mask on bottom half with curve_midtone & hue_shift
        let mut recipe = EditRecipe {
            hdr_edit: true,
            ..Default::default()
        };
        recipe.masks.push(LocalMask {
            id: "local_adj3".to_owned(),
            name: "Bottom Curve+Hue".to_owned(),
            enabled: true,
            inverted: false,
            opacity: 1.0,
            sub_masks: vec![SubMask::LinearGradient {
                start: [0.5, 0.95],
                end: [0.5, 0.50],
                op: MaskCombineOp::Add,
            }],
            adjustments: LocalAdjustments {
                curve_midtone: 40.0,
                hue_shift: 50.0,
                sharpen: 25.0,
                denoise: 10.0,
                ..Default::default()
            },
            ..Default::default()
        });

        gpu.pipeline
            .update_develop(&gpu.device, &gpu.queue, &recipe, OverlayOptions::default());
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let hi_hdr = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 32)
            .expect("hdr specular");
        let mid_masked = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 118)
            .expect("masked midtone");

        assert!(
            hi_hdr[0] > 1.10 && hi_hdr[0] > hi_sdr[0] + 0.15 && hi_hdr[1] > 1.10,
            "HDR edit mode should lift specular highlight above 1.0: sdr={hi_sdr:?} -> hdr={hi_hdr:?}"
        );
        assert!(
            mid_masked[1] > mid_base[1] + 0.12 && mid_masked[0] < mid_base[0] - 0.10,
            "local mask curve_midtone + hue_shift should lift & shift red toward green/yellow: {mid_base:?} -> {mid_masked:?}"
        );
    }

    #[test]
    fn headless_gpu_camera_profiles_monochrome_velvia_and_classic_chrome() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // 4 quadrants: TL=foliage green (in-gamut), TR=blue sky, BL=vivid red, BR=neutral mid-gray
        let img = make_synthetic_linear_image(128, 128, |x, y| match (x < 64, y < 64) {
            (true, true) => [0.14, 0.26, 0.15],
            (false, true) => [0.09, 0.18, 0.42],
            (true, false) => [0.42, 0.14, 0.12],
            (false, false) => [0.18, 0.18, 0.18],
        });

        let base_recipe = EditRecipe::default();
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &base_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let green_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 32)
            .expect("green base");
        let blue_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 32)
            .expect("blue base");

        let chroma_span = |px: [f32; 4]| px[0].max(px[1]).max(px[2]) - px[0].min(px[1]).min(px[2]);

        // 1. Adobe Monochrome produces strictly neutral grayscale (R == G == B) on colorful patches
        let mono_recipe = EditRecipe {
            camera_profile: rawr_core::CameraProfileId::AdobeMonochrome,
            ..Default::default()
        };
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &mono_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let green_mono = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 32)
            .expect("green mono");
        let blue_mono = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 32)
            .expect("blue mono");
        assert!(
            chroma_span(green_mono) < 0.005 && chroma_span(blue_mono) < 0.005,
            "Adobe Monochrome must output neutral grayscale: green={green_mono:?} blue={blue_mono:?}"
        );

        // 2. Fuji Acros B&W outputs neutral grayscale and deepens blue skies more dramatically than Adobe Monochrome
        let acros_recipe = EditRecipe {
            camera_profile: rawr_core::CameraProfileId::FujiAcros,
            ..Default::default()
        };
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &acros_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let blue_acros = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 32)
            .expect("blue acros");
        assert!(
            chroma_span(blue_acros) < 0.005,
            "Fuji Acros must output neutral grayscale: {blue_acros:?}"
        );
        assert!(
            blue_acros[1] < blue_mono[1] - 0.02,
            "Fuji Acros should darken blue sky more dramatically than Adobe Monochrome: mono={blue_mono:?} acros={blue_acros:?}"
        );

        // 3. Fuji Velvia boosts saturation notably above Adobe Color
        let velvia_recipe = EditRecipe {
            camera_profile: rawr_core::CameraProfileId::FujiVelvia,
            ..Default::default()
        };
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &velvia_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let green_velvia = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 32)
            .expect("green velvia");
        assert!(
            chroma_span(green_velvia) > chroma_span(green_base) + 0.06,
            "Fuji Velvia should significantly boost foliage chroma: base={green_base:?} velvia={green_velvia:?}"
        );

        // 4. Fuji Classic Chrome mutes foliage saturation below Adobe Color
        let chrome_recipe = EditRecipe {
            camera_profile: rawr_core::CameraProfileId::FujiClassicChrome,
            ..Default::default()
        };
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &chrome_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let green_chrome = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 32)
            .expect("green chrome");
        assert!(
            chroma_span(green_chrome) < chroma_span(green_base) - 0.05,
            "Fuji Classic Chrome should mute foliage chroma below Adobe Color: base={green_base:?} chrome={green_chrome:?}"
        );
        assert!(
            chroma_span(blue_base) > 0.15,
            "sanity check baseline blue sky had real chroma: {blue_base:?}"
        );
    }

    #[test]
    fn headless_gpu_calibration_shadows_tint_shifts_shadows_only() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // Top half: deep neutral shadows [0.025, 0.025, 0.025]; bottom half: bright neutral highlights [0.75, 0.75, 0.75]
        let img = make_synthetic_linear_image(128, 128, |_x, y| {
            if y < 64 {
                [0.025, 0.025, 0.025]
            } else {
                [0.75, 0.75, 0.75]
            }
        });

        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &EditRecipe::default(),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        // +85 Shadows Tint -> Magenta in shadows (R & B > G), highlights stay neutral
        let mut mag_recipe = EditRecipe::default();
        mag_recipe.calibration.shadows_tint = 85.0;
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &mag_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let sh_mag = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 32)
            .expect("shadow magenta");
        let hi_mag = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 96)
            .expect("highlight after shadow magenta");

        assert!(
            sh_mag[0] > sh_mag[1] + 0.03 && sh_mag[2] > sh_mag[1] + 0.03,
            "positive shadows_tint should push shadows magenta (R,B > G): {sh_mag:?}"
        );
        assert!(
            (hi_mag[0] - hi_mag[1]).abs() < 0.01 && (hi_mag[1] - hi_mag[2]).abs() < 0.01,
            "highlights must remain neutral when shadows_tint is adjusted: {hi_mag:?}"
        );

        // -85 Shadows Tint -> Green in shadows (G > R & B), highlights stay neutral
        let mut grn_recipe = EditRecipe::default();
        grn_recipe.calibration.shadows_tint = -85.0;
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &grn_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let sh_grn = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 32)
            .expect("shadow green");
        let hi_grn = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 96)
            .expect("highlight after shadow green");

        assert!(
            sh_grn[1] > sh_grn[0] + 0.03 && sh_grn[1] > sh_grn[2] + 0.03,
            "negative shadows_tint should push shadows green (G > R,B): {sh_grn:?}"
        );
        assert!(
            (hi_grn[0] - hi_grn[1]).abs() < 0.01 && (hi_grn[1] - hi_grn[2]).abs() < 0.01,
            "highlights must remain neutral when negative shadows_tint is adjusted: {hi_grn:?}"
        );
    }

    #[test]
    fn headless_gpu_brush_auto_mask_snaps_to_object_boundary() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // Crisp vertical edge at x = 64: left = dark blue subject, right = bright warm background
        let img = make_synthetic_linear_image(128, 128, |x, _y| {
            if x < 64 {
                [0.04, 0.10, 0.35]
            } else {
                [0.52, 0.42, 0.22]
            }
        });

        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &EditRecipe::default(),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        // Sample points: x=54 (left side, same region as dab center u=0.42 -> x=54) and x=72 (right side, inside dab radius!)
        let left_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 54, 64)
            .expect("left base");
        let right_base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 72, 64)
            .expect("right base");

        let make_brush_recipe = |auto_mask: bool| {
            let mut r = EditRecipe::default();
            r.masks.push(LocalMask {
                id: "brush_1".to_owned(),
                name: "Auto-Mask Brush".to_owned(),
                enabled: true,
                inverted: false,
                opacity: 1.0,
                sub_masks: vec![SubMask::Brush {
                    dabs: vec![rawr_core::BrushDab {
                        pos: [0.42, 0.50],
                        radius: 0.25,
                        feather: 0.25,
                        flow: 1.0,
                    }],
                    auto_mask,
                    op: MaskCombineOp::Add,
                }],
                adjustments: LocalAdjustments {
                    exposure: 2.0,
                    ..Default::default()
                },
                ..Default::default()
            });
            r
        };

        // 1. With auto_mask = false, dab crosses the edge and brightens BOTH left and right sides
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &make_brush_recipe(false),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let left_unmasked = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 54, 64)
            .expect("left unmasked");
        let right_unmasked = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 72, 64)
            .expect("right unmasked");
        assert!(
            left_unmasked[2] > left_base[2] + 0.15 && right_unmasked[0] > right_base[0] + 0.12,
            "without auto_mask, brush dab must brighten both sides across edge: left {left_base:?}->{left_unmasked:?}, right {right_base:?}->{right_unmasked:?}"
        );

        // 2. With auto_mask = true, dab brightens matching left side strongly while snapping at the edge (right side untouched)
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &make_brush_recipe(true),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let left_automask = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 54, 64)
            .expect("left automask");
        let right_automask = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 72, 64)
            .expect("right automask");
        assert!(
            left_automask[2] > left_base[2] + 0.15,
            "with auto_mask, matching dab region must still brighten strongly: {left_base:?} -> {left_automask:?}"
        );
        assert!(
            (right_automask[0] - right_base[0]).abs() < 0.025
                && (right_automask[1] - right_base[1]).abs() < 0.025,
            "with auto_mask, contrasting side across object edge must be protected from bleed: base={right_base:?} automask={right_automask:?}"
        );
    }

    #[test]
    fn headless_gpu_submask_invert_flips_linear_and_raster_coverage() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // Uniform neutral gray 128x128 image
        let img = make_synthetic_linear_image(128, 128, |_x, _y| [0.18, 0.18, 0.18]);
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &EditRecipe::default(),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 16, 64)
            .expect("baseline");

        // 1. LinearGradient covering left side (full effect x<=0.2, zero effect x>=0.6),
        // with submask 0 inverted -> far-left stays baseline, right side brightens!
        let mut lin_mask = LocalMask {
            id: "sub_inv_lin".to_owned(),
            name: "Inverted Linear SubMask".to_owned(),
            sub_masks: vec![SubMask::LinearGradient {
                start: [0.2, 0.5],
                end: [0.6, 0.5],
                op: MaskCombineOp::Add,
            }],
            adjustments: LocalAdjustments {
                exposure: 2.0,
                ..Default::default()
            },
            ..Default::default()
        };
        lin_mask.set_submask_inverted(0, true);
        let lin_recipe = EditRecipe {
            masks: vec![lin_mask],
            ..Default::default()
        };

        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &lin_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let left_lin = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 8, 64)
            .expect("left inverted linear");
        let right_lin = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 112, 64)
            .expect("right inverted linear");

        assert!(
            (left_lin[1] - base[1]).abs() < 0.02,
            "inverted left linear gradient should leave far-left near baseline: base={base:?} left={left_lin:?}"
        );
        assert!(
            right_lin[1] > base[1] + 0.18,
            "inverted left linear gradient should brighten right half strongly: base={base:?} right={right_lin:?}"
        );

        // 2. Raster AI mask covering top half (y < 64), with submask 0 inverted -> bottom half brightens!
        let mut alpha_r8 = vec![0u8; 128 * 128];
        for y in 0..64usize {
            for x in 0..128usize {
                alpha_r8[y * 128 + x] = 255;
            }
        }
        let mut raster_mask = LocalMask {
            id: "sub_inv_raster".to_owned(),
            name: "Inverted Raster SubMask".to_owned(),
            sub_masks: vec![SubMask::Raster {
                label: "Sky".to_owned(),
                width: 128,
                height: 128,
                alpha_r8,
                op: MaskCombineOp::Add,
                source: None,
            }],
            adjustments: LocalAdjustments {
                exposure: 2.0,
                ..Default::default()
            },
            ..Default::default()
        };
        raster_mask.set_submask_inverted(0, true);
        let raster_recipe = EditRecipe {
            masks: vec![raster_mask],
            ..Default::default()
        };

        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &raster_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let top_ras = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 24)
            .expect("top inverted raster");
        let bot_ras = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 104)
            .expect("bottom inverted raster");

        assert!(
            (top_ras[1] - base[1]).abs() < 0.015,
            "inverted top raster mask must keep top half at baseline: base={base:?} top={top_ras:?}"
        );
        assert!(
            bot_ras[1] > base[1] + 0.18,
            "inverted top raster mask must brighten bottom half strongly: base={base:?} bot={bot_ras:?}"
        );
    }

    #[test]
    fn headless_gpu_raster_mask_refine_expand_contract_and_feather() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // Uniform neutral gray 256x256 image for clean edge distance measurement
        let img = make_synthetic_linear_image(256, 256, |_x, _y| [0.18, 0.18, 0.18]);
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &EditRecipe::default(),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let base = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 220)
            .expect("baseline");

        // Sharp binary raster mask: top half (y < 128) = 255, bottom half (y >= 128) = 0
        let mut alpha_r8 = vec![0u8; 256 * 256];
        for y in 0..128usize {
            for x in 0..256usize {
                alpha_r8[y * 256 + x] = 255;
            }
        }

        let make_recipe = |expand: f32, feather: f32| EditRecipe {
            masks: vec![LocalMask {
                id: "ai_refine".to_owned(),
                name: "AI Refine".to_owned(),
                sub_masks: vec![SubMask::Raster {
                    label: "Subject".to_owned(),
                    width: 256,
                    height: 256,
                    alpha_r8: alpha_r8.clone(),
                    op: MaskCombineOp::Add,
                    source: None,
                }],
                raster_expand: expand,
                raster_feather: feather,
                adjustments: LocalAdjustments {
                    exposure: 2.0,
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        };

        // Sample points relative to sharp edge at y=128:
        // y=125 (3px inside), y=131 (3px outside), y=220 (far outside)
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &make_recipe(0.0, 0.0),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let sharp_in = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 125)
            .expect("sharp inside");
        let sharp_out = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 131)
            .expect("sharp outside");
        assert!(
            sharp_in[1] > base[1] + 0.18 && (sharp_out[1] - base[1]).abs() < 0.015,
            "unrefined sharp edge should brighten y=125 and leave y=131 untouched: in={sharp_in:?} out={sharp_out:?} base={base:?}"
        );

        // 1. Positive raster_expand (+0.9) grows mask outward to cover y=131 while far y=220 stays baseline
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &make_recipe(0.9, 0.0),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let exp_out = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 131)
            .expect("expanded outside");
        let exp_far = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 220)
            .expect("expanded far");
        assert!(
            exp_out[1] > base[1] + 0.15,
            "positive raster_expand should grow mask past y=128 to brighten y=131: base={base:?} exp_out={exp_out:?}"
        );
        assert!(
            (exp_far[1] - base[1]).abs() < 0.015,
            "positive raster_expand must not bleed into far background: base={base:?} exp_far={exp_far:?}"
        );

        // 2. Negative raster_expand (-0.9) contracts mask inward so y=125 returns to baseline
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &make_recipe(-0.9, 0.0),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let con_in = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 125)
            .expect("contracted inside");
        let con_deep = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 40)
            .expect("contracted deep inside");
        assert!(
            (con_in[1] - base[1]).abs() < 0.015,
            "negative raster_expand should contract mask past y=125: base={base:?} con_in={con_in:?}"
        );
        assert!(
            con_deep[1] > base[1] + 0.18,
            "negative raster_expand should keep deep interior brightened: base={base:?} con_deep={con_deep:?}"
        );

        // 3. raster_feather (0.9) produces smooth intermediate falloff across the edge
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &make_recipe(0.0, 0.9),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let feath_in = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 125)
            .expect("feathered inside");
        let feath_out = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 131)
            .expect("feathered outside");
        let feath_far = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 220)
            .expect("feathered far");
        assert!(
            feath_out[1] > base[1] + 0.03 && feath_out[1] < sharp_in[1] - 0.03,
            "raster_feather should produce smooth partial coverage at y=131: base={base:?} feath_out={feath_out:?} sharp_in={sharp_in:?}"
        );
        assert!(
            feath_in[1] > feath_out[1] && feath_in[1] < sharp_in[1] - 0.02,
            "raster_feather should soften y=125 smoothly below full sharp value: feath_in={feath_in:?} feath_out={feath_out:?} sharp_in={sharp_in:?}"
        );
        assert!(
            (feath_far[1] - base[1]).abs() < 0.015,
            "raster_feather must keep far background untouched: base={base:?} feath_far={feath_far:?}"
        );
    }

    #[test]
    fn headless_gpu_hdr_histogram_populates_hdr_bins_only_when_hdr_edit_enabled() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // 128x128 synthetic image: top half bright linear highlights [2.0, 2.0, 2.0], bottom half mid-gray [0.18, 0.18, 0.18]
        let img = make_synthetic_linear_image(128, 128, |_x, y| {
            if y < 64 {
                [2.0, 2.0, 2.0]
            } else {
                [0.18, 0.18, 0.18]
            }
        });

        // 1. SDR mode with high exposure (+2.5 EV): after_tex stays clamped <= 1.0 -> hdr_bins all zero
        let sdr_recipe = EditRecipe {
            exposure: 2.5,
            hdr_edit: false,
            ..Default::default()
        };
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &sdr_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let sdr_hdr_total: u32 = gpu.pipeline.histogram().hdr_bins.iter().sum();
        assert_eq!(
            sdr_hdr_total, 0,
            "SDR mode must leave hdr_bins empty, got {sdr_hdr_total}"
        );

        // 2. HDR mode with high exposure (+2.5 EV): bright top half exceeds 1.0 and populates hdr_bins
        let hdr_recipe = EditRecipe {
            exposure: 2.5,
            hdr_edit: true,
            ..Default::default()
        };
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &hdr_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let hdr_bins = gpu.pipeline.histogram().hdr_bins;
        let hdr_total: u32 = hdr_bins.iter().sum();
        assert!(
            hdr_total >= 128 * 64 / 2,
            "HDR mode with high exposure must populate hdr_bins substantially (got {hdr_total}, bins={hdr_bins:?})"
        );
        // Should land well above 1 stop (> bin 16) for 2.0 * 2^2.5 = 11.3 linear highlights
        let high_stop_total: u32 = hdr_bins[16..].iter().sum();
        assert!(
            high_stop_total > 0,
            "bright HDR highlights should populate multi-stop HDR histogram bins: {hdr_bins:?}"
        );
    }

    #[test]
    fn headless_gpu_hdr_visualization_color_codes_headroom_stops() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // 4 horizontal bands covering SDR + progressively stronger HDR stops:
        // band 0 (y < 32): SDR midtone [0.18]
        // band 1 (32..64): ~0..1 stop HDR [2.0] -> Cyan
        // band 2 (64..96): ~1..2 stops HDR [4.0] -> Green
        // band 3 (96..128): ~3+ stops HDR [28.0] -> Red
        let img = make_synthetic_linear_image(128, 128, |_x, y| {
            if y < 32 {
                [0.18, 0.18, 0.18]
            } else if y < 64 {
                [2.0, 2.0, 2.0]
            } else if y < 96 {
                [4.0, 4.0, 4.0]
            } else {
                [28.0, 28.0, 28.0]
            }
        });

        let hdr_recipe = EditRecipe {
            hdr_edit: true,
            ..Default::default()
        };
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &hdr_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let sdr_plain = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 16)
            .expect("sdr plain");
        let b1_plain = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 48)
            .expect("band1 plain");
        let b2_plain = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 80)
            .expect("band2 plain");
        let b3_plain = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 112)
            .expect("band3 plain");

        assert!(
            b1_plain[0] > 1.0 && b1_plain[0] < 2.0,
            "band1 expected 0..1 stop: {b1_plain:?}"
        );
        assert!(
            b2_plain[0] >= 2.0 && b2_plain[0] < 4.0,
            "band2 expected 1..2 stops: {b2_plain:?}"
        );
        assert!(b3_plain[0] >= 8.0, "band3 expected 3+ stops: {b3_plain:?}");

        // Enable HDR headroom visualization overlay
        let hdr_viz = OverlayOptions {
            show_hdr_visualization: true,
            ..Default::default()
        };
        gpu.pipeline
            .update_develop(&gpu.device, &gpu.queue, &hdr_recipe, hdr_viz);
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let sdr_viz = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 16)
            .expect("sdr viz");
        let b1_viz = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 48)
            .expect("band1 viz");
        let b2_viz = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 80)
            .expect("band2 viz");
        let b3_viz = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 112)
            .expect("band3 viz");

        // SDR band stays unchanged
        assert!(
            (sdr_viz[0] - sdr_plain[0]).abs() < 0.01
                && (sdr_viz[1] - sdr_plain[1]).abs() < 0.01
                && (sdr_viz[2] - sdr_plain[2]).abs() < 0.01,
            "SDR pixel must not be tinted by HDR visualization: plain={sdr_plain:?} viz={sdr_viz:?}"
        );
        // Band 1 (0..1 stop): Cyan (B & G >> R)
        assert!(
            b1_viz[2] > b1_viz[0] + 0.45 && b1_viz[1] > b1_viz[0] + 0.40,
            "0..1 stop HDR pixel must visualize cyan: {b1_viz:?}"
        );
        // Band 2 (1..2 stops): Green (G >> R & B)
        assert!(
            b2_viz[1] > b2_viz[0] + 0.35 && b2_viz[1] > b2_viz[2] + 0.25,
            "1..2 stops HDR pixel must visualize green: {b2_viz:?}"
        );
        // Band 3 (3+ stops): Red (R >> G & B)
        assert!(
            b3_viz[0] > b3_viz[1] + 0.40 && b3_viz[0] > b3_viz[2] + 0.40,
            "3+ stops HDR pixel must visualize red: {b3_viz:?}"
        );
    }

    #[test]
    fn headless_gpu_hdr_viewport_preserves_extended_linear_headroom_above_one() {
        assert!(is_hdr_surface_format(wgpu::TextureFormat::Rgba16Float));
        assert!(is_hdr_surface_format(wgpu::TextureFormat::Rgb10a2Unorm));
        assert!(!is_hdr_surface_format(wgpu::TextureFormat::Bgra8UnormSrgb));
        assert!(!is_hdr_surface_format(wgpu::TextureFormat::Rgba8Unorm));

        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // Bright synthetic 64x64 linear Rec.2020 image developed in HDR Edit mode at +2.5 EV
        let img = make_synthetic_linear_image(64, 64, |_x, _y| [1.5, 1.5, 1.5]);
        let hdr_recipe = EditRecipe {
            exposure: 2.5,
            hdr_edit: true,
            ..Default::default()
        };
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &hdr_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        // Create an offscreen Rgba16Float HDR/EDR render target (64x64)
        let rt = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_test_hdr_viewport_rt"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let rt_view = rt.create_view(&wgpu::TextureViewDescriptor::default());

        gpu.pipeline.render_to_hdr_surface(
            &gpu.device,
            &gpu.queue,
            &rt_view,
            [64.0, 64.0],
            1.0,
            [0.0, 0.0],
            CompareMode::After,
            0.5,
            4.0,
        );

        // Read back the center pixel (32, 32) from the Rgba16Float HDR render target
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_test_hdr_viewport_readback"),
            size: wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rawr_test_hdr_viewport_readback_encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &rt,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 32, y: 32, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));

        let ready = Arc::new(AtomicBool::new(false));
        let ready_clone = Arc::clone(&ready);
        staging
            .slice(0..8)
            .map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    ready_clone.store(true, Ordering::Release);
                }
            });
        let _ = gpu.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        assert!(
            ready.load(Ordering::Acquire),
            "HDR render target readback failed"
        );

        let rgba = {
            let view = staging
                .slice(0..8)
                .get_mapped_range()
                .expect("mapped HDR readback range");
            let halves: &[u16] = bytemuck::cast_slice(&view);
            [
                half::f16::from_bits(halves[0]).to_f32(),
                half::f16::from_bits(halves[1]).to_f32(),
                half::f16::from_bits(halves[2]).to_f32(),
                half::f16::from_bits(halves[3]).to_f32(),
            ]
        };
        staging.unmap();

        assert!(
            rgba[0].is_finite() && rgba[1].is_finite() && rgba[2].is_finite(),
            "HDR viewport output must be finite: {rgba:?}"
        );
        assert!(
            rgba[0] > 1.25 && rgba[1] > 1.25 && rgba[2] > 1.25,
            "Extended-linear HDR viewport must preserve highlights strictly above 1.25 linear: {rgba:?}"
        );
        assert!(
            rgba[0] <= 4.01 && rgba[1] <= 4.01 && rgba[2] <= 4.01,
            "Extended-linear HDR viewport must respect edr_headroom=4.0 cap: {rgba:?}"
        );
        assert!(
            (rgba[3] - 1.0).abs() < 1e-2,
            "HDR viewport alpha should be 1.0: {rgba:?}"
        );
    }

    #[test]
    fn raster_mask_resampling_fast_path_and_bilinear_smoothness() {
        let dim = RASTER_MASK_DIM as usize;
        assert_eq!(dim, 1024);

        // 1. Exact 1024x1024 mask hits zero-copy Cow::Borrowed fast path
        let exact: Vec<u8> = (0..(dim * dim)).map(|i| (i & 0xFF) as u8).collect();
        let fast = resample_alpha_r8_to_mask_dim(RASTER_MASK_DIM, RASTER_MASK_DIM, &exact);
        assert!(
            matches!(fast, std::borrow::Cow::Borrowed(_)),
            "exact 1024x1024 raster mask must use zero-copy fast path"
        );
        assert_eq!(fast.as_ref(), exact.as_slice());

        // 2. Legacy 256x256 step mask upsamples smoothly via bilinear filtering (no stair-step jump)
        let mut legacy = vec![0u8; 256 * 256];
        for y in 0..128usize {
            for x in 0..256usize {
                legacy[y * 256 + x] = 255;
            }
        }
        let up_legacy = resample_alpha_r8_to_mask_dim(256, 256, &legacy);
        assert_eq!(up_legacy.len(), dim * dim);
        assert_eq!(up_legacy[100 * dim + 512], 255);
        assert_eq!(up_legacy[900 * dim + 512], 0);
        let seam_vals: Vec<u8> = (508..516).map(|y| up_legacy[y * dim + 512]).collect();
        assert!(
            seam_vals.iter().any(|&v| v > 0 && v < 255),
            "bilinear upsampling of legacy 256x256 mask should produce smooth seam values: {seam_vals:?}"
        );

        // 3. Non-square aspect-preserving 1024x683 mask resamples cleanly to 1024x1024
        let (nw, nh) = (1024usize, 683usize);
        let mut nonsquare = vec![0u8; nw * nh];
        for y in 0..nh {
            for x in 0..(nw / 2) {
                nonsquare[y * nw + x] = 255;
            }
        }
        let up_ns = resample_alpha_r8_to_mask_dim(nw as u32, nh as u32, &nonsquare);
        assert_eq!(up_ns.len(), dim * dim);
        assert_eq!(up_ns[512 * dim + 100], 255);
        assert_eq!(up_ns[512 * dim + 900], 0);
    }

    #[test]
    fn headless_gpu_local_skin_smooth_and_texture_reduce_blemish_while_preserving_uniform_skin() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // 128x128 synthetic portrait skin patch:
        // - Left half: clean uniform warm skin [0.36, 0.24, 0.18]
        // - Right half: same warm skin with a 3px-radius red/darker blemish at (96, 64)
        //   and a sharp dark eyebrow bar at y = 20..26.
        let img = make_synthetic_linear_image(128, 128, |x, y| {
            let dx = x as f32 - 96.0;
            let dy = y as f32 - 64.0;
            let in_blemish = dx * dx + dy * dy <= 9.0;
            let in_brow = (80..=112).contains(&x) && (20..=26).contains(&y);
            if in_brow {
                [0.03, 0.025, 0.02]
            } else if in_blemish {
                [0.34, 0.14, 0.12]
            } else {
                [0.36, 0.24, 0.18]
            }
        });
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &EditRecipe::default(),
            OverlayOptions::default(),
        );

        let full_mask = vec![255u8; 64 * 64];
        let base_recipe = EditRecipe::default();
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &base_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let base_clean = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 64)
            .expect("base clean skin");
        let base_blemish = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 64)
            .expect("base blemish");
        let base_brow = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 23)
            .expect("base brow");

        let smooth_recipe = EditRecipe {
            masks: vec![LocalMask {
                id: "mask_skin".to_owned(),
                name: "Auto: Smooth Skin".to_owned(),
                enabled: true,
                opacity: 1.0,
                sub_masks: vec![SubMask::Raster {
                    label: "Face Skin".to_owned(),
                    width: 64,
                    height: 64,
                    alpha_r8: full_mask,
                    op: MaskCombineOp::Add,
                    source: None,
                }],
                adjustments: LocalAdjustments {
                    texture: -35.0,
                    skin_smooth: 75.0,
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &smooth_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let smooth_clean = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 64)
            .expect("smooth clean skin");
        let smooth_blemish = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 64)
            .expect("smooth blemish");
        let smooth_brow = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 23)
            .expect("smooth brow");

        let diff_rgb = |a: [f32; 4], b: [f32; 4]| -> f32 {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };

        // 1. Clean uniform skin stays virtually unchanged (no color cast or exposure drift).
        let clean_drift = diff_rgb(base_clean, smooth_clean);
        assert!(
            clean_drift < 0.015,
            "uniform skin should not drift under skin smoothing: base={base_clean:?} smooth={smooth_clean:?}"
        );

        // 2. Red/dark blemish moves significantly closer to surrounding healthy skin.
        let base_blemish_err = diff_rgb(base_blemish, base_clean);
        let smooth_blemish_err = diff_rgb(smooth_blemish, smooth_clean);
        assert!(
            smooth_blemish_err < base_blemish_err * 0.78,
            "skin smoothing should visibly attenuate blemish contrast & redness: before={base_blemish_err:.4} after={smooth_blemish_err:.4}"
        );

        // 3. Sharp high-contrast eyebrow remains dark and crisp (bilateral edge stopping).
        assert!(
            smooth_brow[1] < base_brow[1] + 0.08,
            "sharp dark eyebrow edge must remain crisp: base={base_brow:?} smooth={smooth_brow:?}"
        );

        // 4. Local Whites, Blacks, and Dehaze work cleanly via adj4 on the GPU.
        let tone_recipe = EditRecipe {
            masks: vec![LocalMask {
                id: "mask_tone".to_owned(),
                name: "Local Tone".to_owned(),
                enabled: true,
                opacity: 1.0,
                sub_masks: vec![SubMask::Raster {
                    label: "Full".to_owned(),
                    width: 64,
                    height: 64,
                    alpha_r8: vec![255u8; 64 * 64],
                    op: MaskCombineOp::Add,
                    source: None,
                }],
                adjustments: LocalAdjustments {
                    whites: 40.0,
                    blacks: -45.0,
                    dehaze: 35.0,
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        gpu.pipeline.update_develop(
            &gpu.device,
            &gpu.queue,
            &tone_recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let tone_brow = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 23)
            .expect("local blacks/dehaze brow");
        assert!(
            tone_brow[1] < base_brow[1],
            "negative local blacks + positive dehaze should deepen dark pixels: base={base_brow:?} after={tone_brow:?}"
        );
    }

    #[test]
    fn headless_gpu_lazy_before_tex_allocates_on_compare_and_matches_base() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        let raw = generate_synthetic_bayer_raw(256, 170);

        // 1. Capture ground-truth neutral baseline pixel with EditRecipe::default().
        let neutral = EditRecipe::default();
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &raw,
            &neutral,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(
            !gpu.pipeline.has_before_texture(),
            "before_tex must NOT be allocated in default CompareMode::After"
        );
        let expected_neutral = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
            .expect("neutral baseline pixel");

        // 2. Load with an edited recipe (including custom tone curve & spot patch) in CompareMode::After.
        let mut edited = EditRecipe {
            exposure: 1.6,
            contrast: 25.0,
            shadows: 40.0,
            ..Default::default()
        };
        edited.tone_curve.master_points = vec![[0.0, 0.0], [0.5, 0.72], [1.0, 1.0]];
        edited.spots.push(SpotPatch {
            id: "spot_lazy_before".to_owned(),
            target: [0.12, 0.59],
            source: [0.85, 0.59],
            radius: 0.05,
            feather: 0.25,
            opacity: 1.0,
            is_heal: false,
        });

        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &raw,
            &edited,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(
            !gpu.pipeline.has_before_texture(),
            "before_tex must remain unallocated while CompareMode::After is active"
        );
        assert!(
            gpu.pipeline
                .readback_before_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
                .is_none(),
            "readback_before_pixel_f32 should be None before lazy materialization"
        );

        let after_px = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
            .expect("edited after pixel");
        assert!(
            after_px[1] > expected_neutral[1] + 0.15,
            "edited after pixel should be significantly brighter than neutral: neutral={expected_neutral:?} after={after_px:?}"
        );

        // 3. Switch to CompareMode::Split -> lazily allocates and populates before_tex!
        gpu.pipeline
            .set_compare_mode(&gpu.device, &gpu.queue, CompareMode::Split);
        assert!(
            gpu.pipeline.has_before_texture(),
            "switching to CompareMode::Split must materialize before_tex"
        );

        let before_px = gpu
            .pipeline
            .readback_before_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
            .expect("materialized before pixel");
        for ch in 0..3 {
            assert!(
                (before_px[ch] - expected_neutral[ch]).abs() < 0.004,
                "lazy before_tex channel {ch} must match neutral baseline: before={before_px:?} expected={expected_neutral:?}"
            );
        }

        // 4. Subsequent update_develop with edited recipe must still preserve spot/curve edits cleanly.
        edited.exposure = 1.8;
        gpu.pipeline
            .update_develop(&gpu.device, &gpu.queue, &edited, OverlayOptions::default());
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let after_updated = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
            .expect("updated after pixel");
        assert!(
            after_updated[1] > after_px[1],
            "after_tex should keep updating cleanly after lazy before_tex materialization: {after_px:?} -> {after_updated:?}"
        );
        let before_still = gpu
            .pipeline
            .readback_before_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
            .expect("before pixel remains cached");
        for ch in 0..3 {
            assert!(
                (before_still[ch] - expected_neutral[ch]).abs() < 0.004,
                "before_tex must remain unmodified after further edits: {before_still:?}"
            );
        }
    }

    #[test]
    fn headless_gpu_proxy_downsample_preserves_color_and_export_stays_full_res() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        assert_eq!(gpu.pipeline.proxy_mode(), ViewportProxyMode::AutoProxy);
        assert_eq!(AUTO_PROXY_MAX_DIM, 2560);

        let raw = generate_synthetic_bayer_raw(128, 96);
        let recipe = EditRecipe {
            exposure: 0.4,
            contrast: 15.0,
            vibrance: 10.0,
            ..Default::default()
        };

        // 1. Reference full-resolution render (max_working_dim = None)
        gpu.pipeline.load_decoded_image_with_proxy_limit(
            &gpu.device,
            &gpu.queue,
            &raw,
            &recipe,
            OverlayOptions::default(),
            None,
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(!gpu.pipeline.is_active_image_proxy());
        assert_eq!(gpu.pipeline.image_dimensions(), Some((128, 96)));
        assert_eq!(gpu.pipeline.native_image_dimensions(), Some((128, 96)));

        let (fw, fh, full_px) = gpu
            .pipeline
            .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
            .expect("full-res readback");
        assert_eq!((fw, fh), (128, 96));

        let mean_rgb = |pixels: &[u16]| -> [f64; 3] {
            let count = (pixels.len() / 4).max(1) as f64;
            let mut sum = [0.0f64; 3];
            for px in pixels.as_chunks::<4>().0 {
                sum[0] += f64::from(px[0]) / 65535.0;
                sum[1] += f64::from(px[1]) / 65535.0;
                sum[2] += f64::from(px[2]) / 65535.0;
            }
            [sum[0] / count, sum[1] / count, sum[2] / count]
        };
        let full_mean = mean_rgb(&full_px);

        // 2. Proxy render with max_working_dim = Some(64) on the 128x96 raw photo
        gpu.pipeline.load_decoded_image_with_proxy_limit(
            &gpu.device,
            &gpu.queue,
            &raw,
            &recipe,
            OverlayOptions::default(),
            Some(64),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(
            gpu.pipeline.is_active_image_proxy(),
            "64px working limit on 128x96 image must activate proxy mode"
        );
        assert_eq!(gpu.pipeline.image_dimensions(), Some((64, 48)));
        assert_eq!(
            gpu.pipeline.native_image_dimensions(),
            Some((128, 96)),
            "native_image_dimensions must preserve original full sensor dimensions"
        );

        let (pw, ph, proxy_px) = gpu
            .pipeline
            .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
            .expect("proxy readback");
        assert_eq!((pw, ph), (64, 48));
        let proxy_mean = mean_rgb(&proxy_px);

        for ch in 0..3 {
            assert!(
                (proxy_mean[ch] - full_mean[ch]).abs() < 0.015,
                "proxy mean RGB channel {ch} must match full-res closely: proxy={proxy_mean:?} full={full_mean:?}"
            );
        }

        // Verify DCP override re-demosaic + downsample works cleanly while proxy is active
        gpu.pipeline
            .set_dcp_matrix(&gpu.device, &gpu.queue, Some(Mat3::IDENTITY));
        gpu.pipeline
            .update_develop(&gpu.device, &gpu.queue, &recipe, OverlayOptions::default());
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(gpu.pipeline.is_active_image_proxy());
        gpu.pipeline.set_dcp_matrix(&gpu.device, &gpu.queue, None);

        // 3. Export path (`render_decoded_to_rgba16_srgb`) MUST always stay 100% full native resolution
        let (ew, eh, export_px) = gpu
            .pipeline
            .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &recipe)
            .expect("export readback");
        assert_eq!(
            (ew, eh),
            (128, 96),
            "render_decoded_to_rgba16_srgb must always render at full native resolution"
        );
        assert_eq!(export_px.len(), 128 * 96 * 4);
        assert!(!gpu.pipeline.is_active_image_proxy());

        // 4. Unbounded linear HDR values (> 1.0) survive proxy downsampling cleanly
        let hdr_img = make_synthetic_linear_image(128, 96, |_x, _y| [4.0, 4.0, 4.0]);
        let hdr_recipe = EditRecipe {
            hdr_edit: true,
            ..Default::default()
        };
        gpu.pipeline.load_decoded_image_with_proxy_limit(
            &gpu.device,
            &gpu.queue,
            &hdr_img,
            &hdr_recipe,
            OverlayOptions::default(),
            Some(64),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);
        assert!(gpu.pipeline.is_active_image_proxy());
        let hdr_px = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 24)
            .expect("hdr proxy pixel");
        assert!(
            hdr_px[0] > 1.5 && hdr_px[1] > 1.5 && hdr_px[2] > 1.5,
            "proxy downsample must preserve unbounded linear HDR values > 1.0: {hdr_px:?}"
        );

        // 5. Proxy mode setter round-trips cleanly
        gpu.pipeline
            .set_proxy_mode(ViewportProxyMode::AlwaysFullRes);
        assert_eq!(gpu.pipeline.proxy_mode(), ViewportProxyMode::AlwaysFullRes);
    }

    #[test]
    fn headless_gpu_neutral_black_pixels_never_produce_nan_under_camera_profiles() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // Top half: pure black [0.0, 0.0, 0.0] (OKLab a=0, b=0 -> raw atan2(0,0) would be NaN!).
        // Bottom half: exact neutral gray [0.18, 0.18, 0.18] (also a=0, b=0).
        let img = make_synthetic_linear_image(32, 32, |_x, y| {
            if y < 16 {
                [0.0, 0.0, 0.0]
            } else {
                [0.18, 0.18, 0.18]
            }
        });
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &EditRecipe::default(),
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        for profile in rawr_core::CameraProfileId::ALL {
            let mut recipe = EditRecipe {
                camera_profile: profile,
                vibrance: 45.0,
                saturation: 25.0,
                ..Default::default()
            };
            recipe.hsl.hue[0] = 35.0;
            recipe.hsl.saturation[3] = 40.0;
            recipe.point_colors.push(rawr_core::PointColorSwatch {
                enabled: true,
                src_hue_deg: 27.0,
                src_sat: 0.5,
                src_luma: 0.5,
                range: 0.5,
                hue_shift: 30.0,
                sat_shift: 25.0,
                luma_shift: 10.0,
                visualize_range: false,
            });

            gpu.pipeline.update_develop(
                &gpu.device,
                &gpu.queue,
                &recipe,
                OverlayOptions::default(),
            );
            gpu.pipeline.poll_histogram(&gpu.device, true);

            let black_px = gpu
                .pipeline
                .readback_pixel_f32(&gpu.device, &gpu.queue, 8, 8)
                .expect("black pixel readback");
            let gray_px = gpu
                .pipeline
                .readback_pixel_f32(&gpu.device, &gpu.queue, 8, 24)
                .expect("neutral gray pixel readback");

            for (label, px) in [("black", black_px), ("neutral_gray", gray_px)] {
                for (ch, &v) in px.iter().enumerate() {
                    assert!(
                        v.is_finite() && v >= 0.0,
                        "profile {profile:?} produced non-finite/negative {label} channel {ch}: {px:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn headless_gpu_render_decoded_clears_stale_dcp_and_lut_between_photos() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        let raw = generate_synthetic_bayer_raw(128, 96);
        let neutral = EditRecipe::default();

        // 1. Clean baseline render with neither DCP nor LUT.
        let (bw, bh, base_px) = gpu
            .pipeline
            .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &neutral)
            .expect("baseline render");
        assert_eq!((bw, bh), (128, 96));

        // 2. Write a strongly red-tinted temporary 2x2x2 .cube LUT to disk for photo #1
        //    and also install a stale DCP override matrix beforehand.
        let lut_path =
            std::env::temp_dir().join(format!("rawr_test_lut_leak_{}.cube", std::process::id()));
        let cube_src = "\
TITLE \"Test Warm Shift\"
LUT_3D_SIZE 2
0.20 0.00 0.00
1.00 0.10 0.05
0.20 0.65 0.00
1.00 0.70 0.05
0.20 0.00 0.50
1.00 0.10 0.55
0.20 0.65 0.50
1.00 0.70 0.55
";
        std::fs::write(&lut_path, cube_src).expect("write temp .cube LUT");

        let mut photo1_recipe = EditRecipe {
            lut_path: Some(lut_path.to_string_lossy().into_owned()),
            lut_strength: 100.0,
            ..Default::default()
        };
        let dcp_tint = Mat3([[1.6, 0.0, 0.0], [0.0, 0.7, 0.0], [0.0, 0.0, 0.6]]);
        gpu.pipeline
            .set_dcp_matrix(&gpu.device, &gpu.queue, Some(dcp_tint));

        let (_, _, photo1_px) = gpu
            .pipeline
            .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &photo1_recipe)
            .expect("photo #1 render with LUT");
        let _ = std::fs::remove_file(&lut_path);

        assert_ne!(
            photo1_px, base_px,
            "photo #1 with .cube LUT must visibly differ from baseline"
        );
        assert!(
            gpu.pipeline.dcp_matrix().is_none(),
            "photo #1 had dcp_path=None, so stale DCP matrix must already be cleared"
        );

        // Re-inject both a stale DCP and a stale custom LUT directly, then render photo #2
        // with a clean recipe (dcp_path=None, lut_path=None).
        let warm_lut = Lut3D::parse_cube(cube_src).expect("parse temp LUT");
        gpu.pipeline
            .set_dcp_matrix(&gpu.device, &gpu.queue, Some(dcp_tint));
        gpu.pipeline
            .set_cube_lut(&gpu.device, &gpu.queue, Some(&warm_lut));
        photo1_recipe.lut_path = None;
        photo1_recipe.lut_strength = 100.0;

        let (_, _, photo2_px) = gpu
            .pipeline
            .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &neutral)
            .expect("photo #2 clean render");

        assert!(
            gpu.pipeline.dcp_matrix().is_none(),
            "DCP matrix must be cleared when photo #2 has no dcp_path"
        );
        assert!(
            !gpu.pipeline.has_custom_lut3d,
            "custom 3D LUT must be cleared when photo #2 has no lut_path"
        );
        assert_eq!(
            photo2_px, base_px,
            "photo #2 must match clean baseline bit-for-bit with zero stale DCP/LUT leak"
        );
    }

    #[test]
    fn headless_gpu_optics_denoise_workgroup_tile_preserves_healed_spots() {
        let Ok(mut gpu) = HeadlessGpu::new() else {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            return;
        };

        // Uniform neutral gray 64x64 linear image with two bright red blemishes:
        // blemish #1 at center (32, 32) and blemish #2 at (48, 48) (healed by spot #39
        // to simultaneously prove >32 dynamic spots buffer resizing).
        let img = make_synthetic_linear_image(64, 64, |x, y| {
            let d1 = (x as i32 - 32).abs().max((y as i32 - 32).abs());
            let d2 = (x as i32 - 48).abs().max((y as i32 - 48).abs());
            if d1 <= 2 || d2 <= 1 {
                [4.0, 0.0, 0.0]
            } else {
                [0.25, 0.25, 0.25]
            }
        });

        let mut recipe = EditRecipe::default();
        recipe.detail.denoise_luma = 85.0;
        recipe.detail.denoise_chroma = 85.0;
        // Spot #0 heals the center blemish (32, 32) -> uv (0.5, 0.5) from clean gray (0.15, 0.15)
        recipe.spots.push(SpotPatch {
            id: "heal_center".to_owned(),
            target: [0.5, 0.5],
            source: [0.15, 0.15],
            radius: 0.10,
            feather: 0.15,
            opacity: 1.0,
            is_heal: false,
        });
        // Add 38 harmless off-center spots so spot #39 exceeds the initial 32-spot capacity
        for i in 1..39 {
            recipe.spots.push(SpotPatch {
                id: format!("pad_{i}"),
                target: [0.10, 0.10],
                source: [0.15, 0.15],
                radius: 0.01,
                feather: 0.2,
                opacity: 1.0,
                is_heal: false,
            });
        }
        // Spot #39 heals blemish #2 at (48, 48) -> uv (48.5/64, 48.5/64)
        recipe.spots.push(SpotPatch {
            id: "heal_over_32".to_owned(),
            target: [48.5 / 64.0, 48.5 / 64.0],
            source: [0.15, 0.15],
            radius: 0.08,
            feather: 0.15,
            opacity: 1.0,
            is_heal: false,
        });

        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &recipe,
            OverlayOptions::default(),
        );
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let clean_px = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 10, 10)
            .expect("clean gray pixel");
        let healed_center = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 32)
            .expect("healed center pixel");
        let healed_39 = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 48, 48)
            .expect("healed spot #39 pixel");

        // With the 20x20 workgroup tile caching post-spot pixels, bilateral denoise must NOT
        // bleed the un-healed red blemish back into the healed center!
        assert!(
            (healed_center[0] - healed_center[1]).abs() < 0.02
                && (healed_center[0] - clean_px[0]).abs() < 0.02,
            "bilateral denoise must not bleed un-healed blemish into healed center: center={healed_center:?} clean={clean_px:?}"
        );
        assert!(
            (healed_39[0] - healed_39[1]).abs() < 0.02 && (healed_39[0] - clean_px[0]).abs() < 0.02,
            "spot #39 (>32) must dynamically resize spots buffer and heal cleanly: spot39={healed_39:?} clean={clean_px:?}"
        );
    }

    #[test]
    fn wgsl_workgroup_barriers_are_top_level_for_dx12_warp_safety() {
        // Windows DX12 WARP (Microsoft Basic Render Driver, used by headless CI) crashes with
        // STATUS_ACCESS_VIOLATION in d3d10warp.dll when workgroupBarrier()/storageBarrier() is
        // emitted inside a conditional or loop block. Enforce top-level (brace depth == 1)
        // barriers across all embedded WGSL shaders.
        let shaders = [
            ("demosaic.wgsl", EMBEDDED_DEMOSAIC_WGSL),
            ("optics_denoise.wgsl", EMBEDDED_OPTICS_DENOISE_WGSL),
            ("pyramid.wgsl", EMBEDDED_PYRAMID_WGSL),
            ("develop.wgsl", EMBEDDED_DEVELOP_WGSL),
            ("histogram.wgsl", EMBEDDED_HISTOGRAM_WGSL),
            ("viewport.wgsl", EMBEDDED_VIEWPORT_WGSL),
        ];

        for (name, src) in shaders {
            let mut brace_depth: i32 = 0;
            for (line_idx, raw_line) in src.lines().enumerate() {
                let code = raw_line.split("//").next().unwrap_or("");
                if code.contains("workgroupBarrier(") || code.contains("storageBarrier(") {
                    assert_eq!(
                        brace_depth,
                        1,
                        "{name}:{} places a workgroup/storage barrier at brace depth {brace_depth}; \
                         keep barriers in unconditional top-level control flow for DX12 WARP compatibility",
                        line_idx + 1,
                    );
                }
                for ch in code.chars() {
                    match ch {
                        '{' => brace_depth += 1,
                        '}' => brace_depth -= 1,
                        _ => {}
                    }
                }
            }
        }
    }
}
