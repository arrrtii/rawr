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

mod bindings;
mod color_anchors;
mod color_sample;
mod develop;
mod headless;
mod init;
mod load;
mod mask_readback;
mod masks_pack;
mod optics_pack;
mod readback;
mod resources;
mod strands;
mod types;
mod uniforms;
mod viewport;

#[cfg(test)]
mod tests;

use crate::masks_pack::UploadedRasterLayerKey;
use crate::uniforms::DemosaicUniforms;
use rawr_color::Mat3;
use rawr_core::{GeometrySettings, OpticsSettings, PhotoMetadata, SpotPatch, ToneCurveSettings};
use rawr_optics::{LensDatabase, OpticsMatchInfo};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

pub use color_anchors::{anchor_preview_uv, anchor_source_uv};
pub use color_sample::{ColorPatch, ColorSampleTile};
pub use egui_wgpu::wgpu;
pub use headless::HeadlessGpu;
pub use mask_readback::MaskReadback;
pub use types::{
    AUTO_PROXY_MAX_DIM, CompareMode, GpuError, GpuHistogram, OverlayOptions, ViewportProxyMode,
    is_hdr_surface_format, preferred_surface_format, wgpu_backends_for_pref,
};
pub use viewport::ViewportCallback;

const INITIAL_SPOTS_CAPACITY: usize = 32;
const MAX_LOCAL_MASKS: usize = 16;
const MAX_RASTER_MASK_LAYERS: u32 = 16;
const RASTER_MASK_DIM: u32 = 1024;
const INITIAL_SUBMASK_CAPACITY: usize = 256;
const MAX_POINT_COLORS: usize = 8;
const MAX_RED_EYES: usize = 16;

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
    color_anchor_buf: wgpu::Buffer,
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
    strands: strands::StrandCache,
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
    relight_depth_view: wgpu::TextureView,
    uploaded_relight_depth: Option<rawr_core::RelightDepth>,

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

    /// Returns `true` if the lazy `before_tex` baseline texture is currently allocated in VRAM.
    pub fn has_before_texture(&self) -> bool {
        self.loaded
            .as_ref()
            .is_some_and(|img| img.before_tex.is_some())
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

    /// Returns `true` once the working raster mask texture array has been lazily allocated.
    pub fn has_full_ai_masks_texture(&self) -> bool {
        self.ai_masks_allocated_full
    }

    /// Returns the total number of raster AI mask layer uploads submitted to the GPU.
    pub fn raster_mask_upload_count(&self) -> u64 {
        self.raster_mask_upload_count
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

    pub fn dcp_matrix(&self) -> Option<Mat3> {
        self.dcp_cam_to_rec2020
    }
}
