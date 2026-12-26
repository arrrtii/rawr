//! Lazy-allocated GPU & high-speed CPU Layer Compositor and Pixel Studio Engine (`rawr-gpu`).
//!
//! Provides:
//! - [`ComposeGpuBlender`]: 0-VRAM-at-rest WGSL compute blender (`shaders/compose.wgsl`) supporting
//!   all 16 W3C/PDF blend modes, per-layer opacity/fill/clipping, R8 masks, and affine transforms.
//! - [`ImageLayerCache`]: bounded decoded external image layer cache (`<= 8` images).
//! - [`SelectionState`] & [`SelectionOp`]: scanline anti-aliased lasso, perceptual Magic Wand
//!   (contiguous BFS + global), boolean ops, invert, Gaussian-approx feather, morphological
//!   expand/contract, and mask export.
//! - [`apply_smart_filter`]: GaussianBlur, MotionBlur, RadialBlur, HighPass, UnsharpMask, SurfaceBlur.
//! - [`apply_liquify_mesh`]: parallel bilinear displacement warp renderer.
//! - [`apply_retouch_strokes`]: Dodge, Burn, Sponge, CloneStamp, HealBrush, Paint, Erase, and
//!   PatchTransfer (patch + content-aware move).
//! - [`render_sky_replacement_layer`]: 5 multi-octave procedural skies + custom image sky +
//!   foreground color harmonization tint.
//! - [`render_shape_layer`] & [`render_text_layer`]: anti-aliased SDF vector shapes and crisp
//!   full-ASCII scalable vector-stroke typography with stroke & drop shadow.
//! - [`ComposeRenderer`]: full bottom-to-top non-destructive document compositor and multi-layer
//!   PSD layer extractor ready for `rawr_export::encode_psd_multilayer_rgba8`.

use ab_glyph::{Font, FontArc, GlyphId, PxScale, ScaleFont, point};
use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;
use rawr_color::Lut3D;
use rawr_core::{
    BlendIfChannel, BlendIfSettings, BlendMode, BuiltinSkyPreset, CanvasCropSpec,
    ComposeAdjustment, ComposeDocument, ComposeLayer, ComposeLayerKind, ComposeLayerMask,
    LayerEffects, LayerTransform, LiquifyMesh, RetouchStroke, RetouchStrokeKind,
    SkyReplacementSpec, SmartFilter, TextAlign, TextLayerSpec, ToneRange, VectorShapeKind,
    evaluate_curve_points,
};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet, VecDeque};
use std::f32::consts::PI;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

/// Embedded WGSL compute shader for 16-blend-mode GPU layer compositing.
pub const EMBEDDED_COMPOSE_WGSL: &str = include_str!("../../../shaders/compose.wgsl");

const IMAGE_CACHE_MAX_ENTRIES: usize = 8;
const LUT3D_CACHE_MAX_ENTRIES: usize = 8;
const GPU_TEX_POOL_MAX: usize = 4;
const LAYER_CACHE_MAX_ENTRIES: usize = 32;

const FLAG_HAS_MASK: u32 = 1;
const FLAG_MASK_INVERTED: u32 = 2;
const FLAG_CLIP_TO_BELOW: u32 = 4;
const FLAG_FLIP_H: u32 = 8;
const FLAG_FLIP_V: u32 = 16;
const FLAG_MASK_LINKED: u32 = 32;
const FLAG_HAS_BLEND_IF: u32 = 64;

#[inline]
fn blend_if_channel_u32(channel: BlendIfChannel) -> u32 {
    match channel {
        BlendIfChannel::Gray => 0,
        BlendIfChannel::Red => 1,
        BlendIfChannel::Green => 2,
        BlendIfChannel::Blue => 3,
    }
}

/// Full compositing options passed to GPU and CPU layer blenders.
#[derive(Clone, Copy)]
pub struct BlendLayerOptions<'a> {
    pub blend_mode: BlendMode,
    pub opacity: f32,
    pub fill_opacity: f32,
    pub clip_to_below: bool,
    pub transform: &'a LayerTransform,
    pub mask: Option<(&'a [u8], u32, u32, bool)>,
    pub mask_linked: bool,
    pub blend_if: &'a BlendIfSettings,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ComposeUniformParams {
    width: u32,
    height: u32,
    src_width: u32,
    src_height: u32,

    mask_width: u32,
    mask_height: u32,
    blend_mode: u32,
    flags: u32,

    opacity: f32,
    fill_opacity: f32,
    offset_x: f32,
    offset_y: f32,

    scale_x: f32,
    scale_y: f32,
    rotation_rad: f32,
    skew_x: f32,

    skew_y: f32,
    blend_if_channel: u32,
    _pad0: f32,
    _pad1: f32,

    this_black: [f32; 2],
    this_white: [f32; 2],

    under_black: [f32; 2],
    under_white: [f32; 2],
}

struct ComposeCanvasTextures {
    width: u32,
    height: u32,
    ping_tex: wgpu::Texture,
    ping_view: wgpu::TextureView,
    pong_tex: wgpu::Texture,
    pong_view: wgpu::TextureView,
    ping_is_current: bool,
    staging_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,
}

struct ComposeSizedTexture {
    width: u32,
    height: u32,
    tex: wgpu::Texture,
    view: wgpu::TextureView,
}

struct ComposeGpuState {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    params_buf: wgpu::Buffer,
    dummy_mask_tex: wgpu::Texture,
    dummy_mask_view: wgpu::TextureView,
    dummy_mask_initialized: bool,
    canvas: Option<ComposeCanvasTextures>,
    src_pool: Vec<ComposeSizedTexture>,
    mask_pool: Vec<ComposeSizedTexture>,
}

fn acquire_pooled_texture<'a>(
    pool: &'a mut Vec<ComposeSizedTexture>,
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    label: &str,
) -> Result<&'a ComposeSizedTexture, String> {
    let max_dim = device.limits().max_texture_dimension_2d;
    if width > max_dim || height > max_dim {
        return Err(format!(
            "texture dimensions {width}x{height} exceed GPU max_texture_dimension_2d ({max_dim})"
        ));
    }
    if let Some(pos) = pool
        .iter()
        .position(|t| t.width == width && t.height == height)
    {
        if pos + 1 != pool.len() {
            let entry = pool.remove(pos);
            pool.push(entry);
        }
        return Ok(pool.last().expect("pooled texture present"));
    }

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    if pool.len() >= GPU_TEX_POOL_MAX {
        pool.remove(0);
    }
    pool.push(ComposeSizedTexture {
        width,
        height,
        tex,
        view,
    });
    Ok(pool.last().expect("newly allocated pooled texture present"))
}

/// Lazy-allocated GPU compute layer blender powered by `shaders/compose.wgsl`.
///
/// Allocates **0 bytes of VRAM** at rest until [`Self::ensure_gpu_initialized`] (or
/// [`Self::blend_layer_gpu`]) is called, and immediately frees all GPU pipelines and scratch
/// textures when [`Self::release_gpu`] is invoked.
#[derive(Default)]
pub struct ComposeGpuBlender {
    gpu: Option<ComposeGpuState>,
}

impl ComposeGpuBlender {
    /// Creates an idle blender with zero GPU allocations.
    pub fn new() -> Self {
        Self { gpu: None }
    }

    /// Returns `true` when GPU pipelines and scratch buffers are currently allocated.
    pub fn is_gpu_initialized(&self) -> bool {
        self.gpu.is_some()
    }

    /// Lazily initializes the WGSL compute pipeline and bind-group layout on `device`.
    pub fn ensure_gpu_initialized(&mut self, device: &wgpu::Device) {
        if self.gpu.is_some() {
            return;
        }

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rawr_compose_bgl"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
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
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rawr_compose_wgsl"),
            source: wgpu::ShaderSource::Wgsl(EMBEDDED_COMPOSE_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rawr_compose_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rawr_compose_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_compose_params"),
            size: std::mem::size_of::<ComposeUniformParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dummy_mask_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_compose_dummy_mask"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let dummy_mask_view = dummy_mask_tex.create_view(&wgpu::TextureViewDescriptor::default());

        self.gpu = Some(ComposeGpuState {
            pipeline,
            bgl,
            params_buf,
            dummy_mask_tex,
            dummy_mask_view,
            dummy_mask_initialized: false,
            canvas: None,
            src_pool: Vec::new(),
            mask_pool: Vec::new(),
        });
    }

    /// Immediately releases all GPU pipelines, textures, and staging buffers back to the OS/driver.
    pub fn release_gpu(&mut self) {
        self.gpu = None;
    }

    /// Returns `true` when `width x height` fits within the device's 2D texture dimension
    /// limit and RGBA8 staging readback buffer size limit.
    pub fn can_handle_dimensions(device: &wgpu::Device, width: u32, height: u32) -> bool {
        if width == 0 || height == 0 {
            return true;
        }
        let limits = device.limits();
        let max_tex_dim = limits.max_texture_dimension_2d;
        if width > max_tex_dim || height > max_tex_dim {
            return false;
        }
        let Some(unpadded_bpr) = width.checked_mul(4) else {
            return false;
        };
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let Some(padded_bpr) = unpadded_bpr.div_ceil(align).checked_mul(align) else {
            return false;
        };
        let Some(staging_size) = u64::from(padded_bpr).checked_mul(u64::from(height)) else {
            return false;
        };
        staging_size <= limits.max_buffer_size
    }

    /// Uploads an initial `width x height` RGBA8 canvas into the GPU ping-pong accumulator.
    ///
    /// Consecutive calls to [`Self::dispatch_blend_ping_pong`] then composite directly
    /// `ping -> pong -> ping` on the GPU without any intermediate CPU readbacks until
    /// [`Self::readback_canvas_gpu`] is invoked.
    pub fn upload_canvas_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dst_rgba8: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        if !Self::can_handle_dimensions(device, width, height) {
            return Err(format!(
                "canvas dimensions {width}x{height} exceed GPU texture/buffer limits"
            ));
        }
        let expected_dst = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "canvas size overflow".to_owned())?;
        if dst_rgba8.len() != expected_dst {
            return Err(format!(
                "dst_rgba8 length mismatch: expected {expected_dst}, got {}",
                dst_rgba8.len()
            ));
        }

        self.ensure_gpu_initialized(device);
        let state = self
            .gpu
            .as_mut()
            .expect("ComposeGpuState must exist after ensure_gpu_initialized");

        let canvas_needs_alloc = state
            .canvas
            .as_ref()
            .is_none_or(|c| c.width != width || c.height != height);
        if canvas_needs_alloc {
            let extent = wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            };
            let usage = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC;
            let ping_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rawr_compose_ping"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage,
                view_formats: &[],
            });
            let ping_view = ping_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let pong_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rawr_compose_pong"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage,
                view_formats: &[],
            });
            let pong_view = pong_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let unpadded_bpr = width * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bytes_per_row = unpadded_bpr.div_ceil(align) * align;
            let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rawr_compose_readback"),
                size: u64::from(padded_bytes_per_row) * u64::from(height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            state.canvas = Some(ComposeCanvasTextures {
                width,
                height,
                ping_tex,
                ping_view,
                pong_tex,
                pong_view,
                ping_is_current: true,
                staging_buf,
                padded_bytes_per_row,
            });
        }

        let canvas = state.canvas.as_mut().expect("canvas textures allocated");
        canvas.ping_is_current = true;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &canvas.ping_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            dst_rgba8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// Dispatches a single layer blend directly onto the GPU ping-pong textures (`ping <-> pong`)
    /// with zero CPU readback stall.
    pub fn dispatch_blend_ping_pong(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src_rgba8: &[u8],
        src_width: u32,
        src_height: u32,
        opts: &BlendLayerOptions<'_>,
    ) -> Result<(), String> {
        if src_width == 0 || src_height == 0 {
            return Ok(());
        }
        let expected_src = (src_width as usize)
            .checked_mul(src_height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "source layer size overflow".to_owned())?;
        if src_rgba8.len() != expected_src {
            return Err(format!(
                "src_rgba8 length mismatch: expected {expected_src}, got {}",
                src_rgba8.len()
            ));
        }
        let max_tex_dim = device.limits().max_texture_dimension_2d;
        if src_width > max_tex_dim || src_height > max_tex_dim {
            return Err(format!(
                "source layer dimensions {src_width}x{src_height} exceed GPU max_texture_dimension_2d ({max_tex_dim})"
            ));
        }
        if let Some((m_bytes, mw, mh, _)) = opts.mask {
            let expected_mask = (mw as usize).saturating_mul(mh as usize);
            if mw == 0 || mh == 0 || m_bytes.len() != expected_mask {
                return Err(format!(
                    "mask length mismatch for {mw}x{mh}: expected {expected_mask}, got {}",
                    m_bytes.len()
                ));
            }
            if mw > max_tex_dim || mh > max_tex_dim {
                return Err(format!(
                    "mask dimensions {mw}x{mh} exceed GPU max_texture_dimension_2d ({max_tex_dim})"
                ));
            }
        }

        let state = self
            .gpu
            .as_mut()
            .ok_or_else(|| "GPU blender not initialized for ping-pong dispatch".to_owned())?;
        let (width, height) = {
            let canvas = state
                .canvas
                .as_ref()
                .ok_or_else(|| "GPU ping-pong canvas not uploaded".to_owned())?;
            (canvas.width, canvas.height)
        };

        // Initialize the 1x1 `[255u8]` dummy mask texture ONCE per GPU lifecycle instead of
        // issuing a redundant `queue.write_texture` on every unmasked layer.
        if !state.dummy_mask_initialized {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &state.dummy_mask_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &[255u8],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(1),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            state.dummy_mask_initialized = true;
        }

        let src_gpu = acquire_pooled_texture(
            &mut state.src_pool,
            device,
            src_width,
            src_height,
            wgpu::TextureFormat::Rgba8Unorm,
            "rawr_compose_src",
        )?;

        let mut flags = 0u32;
        if opts.clip_to_below {
            flags |= FLAG_CLIP_TO_BELOW;
        }
        if opts.transform.flip_h {
            flags |= FLAG_FLIP_H;
        }
        if opts.transform.flip_v {
            flags |= FLAG_FLIP_V;
        }
        if opts.mask_linked {
            flags |= FLAG_MASK_LINKED;
        }
        if !opts.blend_if.is_identity() {
            flags |= FLAG_HAS_BLEND_IF;
        }

        let (mask_w, mask_h, mask_view) = if let Some((m_bytes, mw, mh, inverted)) = opts.mask {
            flags |= FLAG_HAS_MASK;
            if inverted {
                flags |= FLAG_MASK_INVERTED;
            }
            let mask_gpu = acquire_pooled_texture(
                &mut state.mask_pool,
                device,
                mw,
                mh,
                wgpu::TextureFormat::R8Unorm,
                "rawr_compose_mask",
            )?;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &mask_gpu.tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                m_bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mw),
                    rows_per_image: Some(mh),
                },
                wgpu::Extent3d {
                    width: mw,
                    height: mh,
                    depth_or_array_layers: 1,
                },
            );
            (mw, mh, &mask_gpu.view)
        } else {
            (1, 1, &state.dummy_mask_view)
        };

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &src_gpu.tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            src_rgba8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(src_width * 4),
                rows_per_image: Some(src_height),
            },
            wgpu::Extent3d {
                width: src_width,
                height: src_height,
                depth_or_array_layers: 1,
            },
        );

        let uniform = ComposeUniformParams {
            width,
            height,
            src_width,
            src_height,
            mask_width: mask_w,
            mask_height: mask_h,
            blend_mode: opts.blend_mode.as_u32(),
            flags,
            opacity: opts.opacity.clamp(0.0, 1.0),
            fill_opacity: opts.fill_opacity.clamp(0.0, 1.0),
            offset_x: opts.transform.offset_uv[0],
            offset_y: opts.transform.offset_uv[1],
            scale_x: opts.transform.scale[0],
            scale_y: opts.transform.scale[1],
            rotation_rad: opts.transform.rotation_deg.to_radians(),
            skew_x: opts.transform.skew[0],
            skew_y: opts.transform.skew[1],
            blend_if_channel: blend_if_channel_u32(opts.blend_if.channel),
            _pad0: 0.0,
            _pad1: 0.0,
            this_black: opts.blend_if.this_black,
            this_white: opts.blend_if.this_white,
            under_black: opts.blend_if.underlying_black,
            under_white: opts.blend_if.underlying_white,
        };
        queue.write_buffer(&state.params_buf, 0, bytemuck::bytes_of(&uniform));

        let canvas = state.canvas.as_mut().expect("canvas textures allocated");
        let (dst_view, out_view) = if canvas.ping_is_current {
            (&canvas.ping_view, &canvas.pong_view)
        } else {
            (&canvas.pong_view, &canvas.ping_view)
        };

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rawr_compose_bg"),
            layout: &state.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(dst_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&src_gpu.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: state.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(out_view),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rawr_compose_ping_pong_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rawr_compose_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&state.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }
        queue.submit(Some(encoder.finish()));
        canvas.ping_is_current = !canvas.ping_is_current;
        Ok(())
    }

    /// Reads back the current GPU ping-pong canvas texture into CPU RGBA8 memory.
    pub fn readback_canvas_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<u8>, String> {
        let state = self
            .gpu
            .as_ref()
            .ok_or_else(|| "GPU blender not initialized for readback".to_owned())?;
        let canvas = state
            .canvas
            .as_ref()
            .ok_or_else(|| "GPU ping-pong canvas not allocated".to_owned())?;
        let (width, height) = (canvas.width, canvas.height);
        let expected_dst = (width as usize) * (height as usize) * 4;
        let current_tex = if canvas.ping_is_current {
            &canvas.ping_tex
        } else {
            &canvas.pong_tex
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rawr_compose_readback_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: current_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &canvas.staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(canvas.padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let ready = Arc::new(AtomicBool::new(false));
        let ready_clone = Arc::clone(&ready);
        let slice = canvas.staging_buf.slice(..);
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
            return Err("GPU compose readback map_async failed".to_owned());
        }

        let mut out = vec![0u8; expected_dst];
        {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| format!("GPU compose mapped range error: {e:?}"))?;
            let row_bytes = (width as usize) * 4;
            let stride = canvas.padded_bytes_per_row as usize;
            for y in 0..height as usize {
                let src_row = &mapped[y * stride..y * stride + row_bytes];
                let dst_row = &mut out[y * row_bytes..(y + 1) * row_bytes];
                dst_row.copy_from_slice(src_row);
            }
        }
        canvas.staging_buf.unmap();
        Ok(out)
    }

    /// Blends a full-canvas `src_rgba8` layer over `dst_rgba8` on the GPU using `shaders/compose.wgsl`.
    #[allow(clippy::too_many_arguments)]
    pub fn blend_layer_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dst_rgba8: &[u8],
        src_rgba8: &[u8],
        width: u32,
        height: u32,
        blend_mode: BlendMode,
        opacity: f32,
        fill_opacity: f32,
        clip_to_below: bool,
        transform: &LayerTransform,
        mask: Option<(&[u8], u32, u32, bool)>,
    ) -> Result<Vec<u8>, String> {
        let default_bif = BlendIfSettings::default();
        self.blend_layer_gpu_ex(
            device,
            queue,
            dst_rgba8,
            width,
            height,
            src_rgba8,
            width,
            height,
            &BlendLayerOptions {
                blend_mode,
                opacity,
                fill_opacity,
                clip_to_below,
                transform,
                mask,
                mask_linked: false,
                blend_if: &default_bif,
            },
        )
    }

    /// Blends a `src_width x src_height` RGBA8 layer over a `width x height` RGBA8 accumulator on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn blend_layer_gpu_sized(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dst_rgba8: &[u8],
        width: u32,
        height: u32,
        src_rgba8: &[u8],
        src_width: u32,
        src_height: u32,
        blend_mode: BlendMode,
        opacity: f32,
        fill_opacity: f32,
        clip_to_below: bool,
        transform: &LayerTransform,
        mask: Option<(&[u8], u32, u32, bool)>,
    ) -> Result<Vec<u8>, String> {
        let default_bif = BlendIfSettings::default();
        self.blend_layer_gpu_ex(
            device,
            queue,
            dst_rgba8,
            width,
            height,
            src_rgba8,
            src_width,
            src_height,
            &BlendLayerOptions {
                blend_mode,
                opacity,
                fill_opacity,
                clip_to_below,
                transform,
                mask,
                mask_linked: false,
                blend_if: &default_bif,
            },
        )
    }

    /// Blends a `src_width x src_height` RGBA8 layer over `dst_rgba8` on the GPU with full
    /// [`BlendLayerOptions`] (`mask_linked`, `BlendIfSettings`, affine transform, etc.).
    #[allow(clippy::too_many_arguments)]
    pub fn blend_layer_gpu_ex(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dst_rgba8: &[u8],
        width: u32,
        height: u32,
        src_rgba8: &[u8],
        src_width: u32,
        src_height: u32,
        opts: &BlendLayerOptions<'_>,
    ) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 || src_width == 0 || src_height == 0 {
            return Ok(Vec::new());
        }
        self.upload_canvas_gpu(device, queue, dst_rgba8, width, height)?;
        self.dispatch_blend_ping_pong(device, queue, src_rgba8, src_width, src_height, opts)?;
        self.readback_canvas_gpu(device, queue)
    }
}

// ============================================================================
// CPU Reference 16-Blend-Mode Compositor (bit-consistent with compose.wgsl)
// ============================================================================

#[inline]
fn blend_hard_light_ch(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        2.0 * b * s
    } else {
        1.0 - 2.0 * (1.0 - b) * (1.0 - s)
    }
}

#[inline]
fn blend_soft_light_ch(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        b - (1.0 - 2.0 * s) * b * (1.0 - b)
    } else {
        let d = if b <= 0.25 {
            ((16.0 * b - 12.0) * b + 4.0) * b
        } else {
            b.max(0.0).sqrt()
        };
        b + (2.0 * s - 1.0) * (d - b)
    }
}

#[inline]
fn blend_color_dodge_ch(b: f32, s: f32) -> f32 {
    if b <= 0.0 {
        0.0
    } else if s >= 1.0 {
        1.0
    } else {
        (b / (1.0 - s).max(1e-6)).min(1.0)
    }
}

#[inline]
fn blend_color_burn_ch(b: f32, s: f32) -> f32 {
    if b >= 1.0 {
        1.0
    } else if s <= 0.0 {
        0.0
    } else {
        1.0 - ((1.0 - b) / s.max(1e-6)).min(1.0)
    }
}

#[inline]
fn blend_linear_light_ch(b: f32, s: f32) -> f32 {
    (b + 2.0 * s - 1.0).clamp(0.0, 1.0)
}

#[inline]
fn w3c_lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn w3c_clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = w3c_lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 {
        let denom = (l - n).max(1e-6);
        for ch in &mut c {
            *ch = l + ((*ch - l) * l) / denom;
        }
    }
    if x > 1.0 {
        let denom = (x - l).max(1e-6);
        for ch in &mut c {
            *ch = l + ((*ch - l) * (1.0 - l)) / denom;
        }
    }
    [
        c[0].clamp(0.0, 1.0),
        c[1].clamp(0.0, 1.0),
        c[2].clamp(0.0, 1.0),
    ]
}

#[inline]
fn w3c_set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - w3c_lum(c);
    w3c_clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline]
fn w3c_sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn w3c_set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let c_min = c[0].min(c[1]).min(c[2]);
    let c_max = c[0].max(c[1]).max(c[2]);
    let span = c_max - c_min;
    if span <= 1e-6 {
        return [0.0, 0.0, 0.0];
    }
    [
        ((c[0] - c_min) * s) / span,
        ((c[1] - c_min) * s) / span,
        ((c[2] - c_min) * s) / span,
    ]
}

/// Evaluates any of the 16 W3C/PDF [`BlendMode`]s on normalized `[0..=1]` RGB triplets.
#[inline]
pub fn blend_rgb_cpu(cb: [f32; 3], cs: [f32; 3], mode: BlendMode) -> [f32; 3] {
    match mode {
        BlendMode::Normal => cs,
        BlendMode::Multiply => [cb[0] * cs[0], cb[1] * cs[1], cb[2] * cs[2]],
        BlendMode::Screen => [
            cb[0] + cs[0] - cb[0] * cs[0],
            cb[1] + cs[1] - cb[1] * cs[1],
            cb[2] + cs[2] - cb[2] * cs[2],
        ],
        BlendMode::Overlay => [
            blend_hard_light_ch(cs[0], cb[0]),
            blend_hard_light_ch(cs[1], cb[1]),
            blend_hard_light_ch(cs[2], cb[2]),
        ],
        BlendMode::SoftLight => [
            blend_soft_light_ch(cb[0], cs[0]),
            blend_soft_light_ch(cb[1], cs[1]),
            blend_soft_light_ch(cb[2], cs[2]),
        ],
        BlendMode::HardLight => [
            blend_hard_light_ch(cb[0], cs[0]),
            blend_hard_light_ch(cb[1], cs[1]),
            blend_hard_light_ch(cb[2], cs[2]),
        ],
        BlendMode::ColorDodge => [
            blend_color_dodge_ch(cb[0], cs[0]),
            blend_color_dodge_ch(cb[1], cs[1]),
            blend_color_dodge_ch(cb[2], cs[2]),
        ],
        BlendMode::ColorBurn => [
            blend_color_burn_ch(cb[0], cs[0]),
            blend_color_burn_ch(cb[1], cs[1]),
            blend_color_burn_ch(cb[2], cs[2]),
        ],
        BlendMode::LinearLight => [
            blend_linear_light_ch(cb[0], cs[0]),
            blend_linear_light_ch(cb[1], cs[1]),
            blend_linear_light_ch(cb[2], cs[2]),
        ],
        BlendMode::Darken => [cb[0].min(cs[0]), cb[1].min(cs[1]), cb[2].min(cs[2])],
        BlendMode::Lighten => [cb[0].max(cs[0]), cb[1].max(cs[1]), cb[2].max(cs[2])],
        BlendMode::Difference => [
            (cb[0] - cs[0]).abs(),
            (cb[1] - cs[1]).abs(),
            (cb[2] - cs[2]).abs(),
        ],
        BlendMode::Hue => w3c_set_lum(w3c_set_sat(cs, w3c_sat(cb)), w3c_lum(cb)),
        BlendMode::Saturation => w3c_set_lum(w3c_set_sat(cb, w3c_sat(cs)), w3c_lum(cb)),
        BlendMode::Color => w3c_set_lum(cs, w3c_lum(cb)),
        BlendMode::Luminosity => w3c_set_lum(cb, w3c_lum(cs)),
    }
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn sample_bilinear_rgba8(rgba: &[u8], w: u32, h: u32, u: f32, v: f32) -> [f32; 4] {
    let wi = w as i32;
    let hi = h as i32;
    let fx = u * w as f32 - 0.5;
    let fy = v * h as f32 - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let cx0 = x0.clamp(0, wi - 1) as usize;
    let cx1 = (x0 + 1).clamp(0, wi - 1) as usize;
    let cy0 = y0.clamp(0, hi - 1) as usize;
    let cy1 = (y0 + 1).clamp(0, hi - 1) as usize;
    let wu = w as usize;

    let i00 = (cy0 * wu + cx0) * 4;
    let i10 = (cy0 * wu + cx1) * 4;
    let i01 = (cy1 * wu + cx0) * 4;
    let i11 = (cy1 * wu + cx1) * 4;

    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let top = f32::from(rgba[i00 + c]) * (1.0 - tx) + f32::from(rgba[i10 + c]) * tx;
        let bot = f32::from(rgba[i01 + c]) * (1.0 - tx) + f32::from(rgba[i11 + c]) * tx;
        out[c] = (top * (1.0 - ty) + bot * ty) / 255.0;
    }
    out
}

#[inline]
fn sample_bilinear_r8(alpha: &[u8], w: u32, h: u32, u: f32, v: f32) -> f32 {
    let wi = w as i32;
    let hi = h as i32;
    let fx = u * w as f32 - 0.5;
    let fy = v * h as f32 - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let cx0 = x0.clamp(0, wi - 1) as usize;
    let cx1 = (x0 + 1).clamp(0, wi - 1) as usize;
    let cy0 = y0.clamp(0, hi - 1) as usize;
    let cy1 = (y0 + 1).clamp(0, hi - 1) as usize;
    let wu = w as usize;

    let top = f32::from(alpha[cy0 * wu + cx0]) * (1.0 - tx) + f32::from(alpha[cy0 * wu + cx1]) * tx;
    let bot = f32::from(alpha[cy1 * wu + cx0]) * (1.0 - tx) + f32::from(alpha[cy1 * wu + cx1]) * tx;
    (top * (1.0 - ty) + bot * ty) / 255.0
}

/// CPU parallel reference layer blender matching `shaders/compose.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn blend_layer_cpu(
    dst_rgba8: &[u8],
    src_rgba8: &[u8],
    width: u32,
    height: u32,
    blend_mode: BlendMode,
    opacity: f32,
    fill_opacity: f32,
    clip_to_below: bool,
    transform: &LayerTransform,
    mask: Option<(&[u8], u32, u32, bool)>,
) -> Vec<u8> {
    blend_layer_cpu_sized(
        dst_rgba8,
        width,
        height,
        src_rgba8,
        width,
        height,
        blend_mode,
        opacity,
        fill_opacity,
        clip_to_below,
        transform,
        mask,
    )
}

/// CPU parallel layer blender supporting arbitrary source dimensions `(src_width, src_height)`.
#[allow(clippy::too_many_arguments)]
pub fn blend_layer_cpu_sized(
    dst_rgba8: &[u8],
    width: u32,
    height: u32,
    src_rgba8: &[u8],
    src_width: u32,
    src_height: u32,
    blend_mode: BlendMode,
    opacity: f32,
    fill_opacity: f32,
    clip_to_below: bool,
    transform: &LayerTransform,
    mask: Option<(&[u8], u32, u32, bool)>,
) -> Vec<u8> {
    let default_bif = BlendIfSettings::default();
    blend_layer_cpu_ex(
        dst_rgba8,
        width,
        height,
        src_rgba8,
        src_width,
        src_height,
        &BlendLayerOptions {
            blend_mode,
            opacity,
            fill_opacity,
            clip_to_below,
            transform,
            mask,
            mask_linked: false,
            blend_if: &default_bif,
        },
    )
}

/// CPU parallel reference layer blender with full [`BlendLayerOptions`] parity (`mask_linked`,
/// `BlendIfSettings`, affine transform, all 16 W3C/PDF blend modes).
#[allow(clippy::too_many_arguments)]
pub fn blend_layer_cpu_ex(
    dst_rgba8: &[u8],
    width: u32,
    height: u32,
    src_rgba8: &[u8],
    src_width: u32,
    src_height: u32,
    opts: &BlendLayerOptions<'_>,
) -> Vec<u8> {
    if width == 0 || height == 0 || src_width == 0 || src_height == 0 {
        return Vec::new();
    }
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; w * h * 4];
    let op_mul = opts.opacity.clamp(0.0, 1.0) * opts.fill_opacity.clamp(0.0, 1.0);
    let identity_xform = opts.transform.is_identity();
    let identity_same_size = identity_xform && src_width == width && src_height == height;
    let has_blend_if = !opts.blend_if.is_identity();

    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let dst_row = &dst_rgba8[y * w * 4..(y + 1) * w * 4];
            let dst_v = (y as f32 + 0.5) / height as f32;

            for x in 0..w {
                let px = x * 4;
                let dst = [
                    f32::from(dst_row[px]) / 255.0,
                    f32::from(dst_row[px + 1]) / 255.0,
                    f32::from(dst_row[px + 2]) / 255.0,
                    f32::from(dst_row[px + 3]) / 255.0,
                ];
                let dst_u = (x as f32 + 0.5) / width as f32;
                let [su, sv] = if identity_xform {
                    [dst_u, dst_v]
                } else {
                    opts.transform.inverse_map_uv([dst_u, dst_v])
                };

                let src = if identity_same_size {
                    let sidx = (y * w + x) * 4;
                    [
                        f32::from(src_rgba8[sidx]) / 255.0,
                        f32::from(src_rgba8[sidx + 1]) / 255.0,
                        f32::from(src_rgba8[sidx + 2]) / 255.0,
                        f32::from(src_rgba8[sidx + 3]) / 255.0,
                    ]
                } else if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    sample_bilinear_rgba8(src_rgba8, src_width, src_height, su, sv)
                } else {
                    [0.0, 0.0, 0.0, 0.0]
                };

                let mask_val = if let Some((m_bytes, mw, mh, inverted)) = opts.mask {
                    let [mu, mv] = if opts.mask_linked {
                        [su, sv]
                    } else {
                        [dst_u, dst_v]
                    };
                    let raw_m = if !(0.0..=1.0).contains(&mu) || !(0.0..=1.0).contains(&mv) {
                        0.0
                    } else if (!opts.mask_linked || identity_xform) && mw == width && mh == height {
                        f32::from(m_bytes[y * w + x]) / 255.0
                    } else {
                        sample_bilinear_r8(m_bytes, mw, mh, mu, mv)
                    };
                    if inverted { 1.0 - raw_m } else { raw_m }
                } else {
                    1.0
                };

                let cb = [dst[0], dst[1], dst[2]];
                let cs = [src[0], src[1], src[2]];
                let blend_if_val = if has_blend_if {
                    opts.blend_if.evaluate(cs, cb)
                } else {
                    1.0
                };

                let eff_alpha = (src[3] * mask_val * blend_if_val * op_mul).clamp(0.0, 1.0);
                if eff_alpha <= 1e-6 {
                    out_row[px..px + 4].copy_from_slice(&dst_row[px..px + 4]);
                    continue;
                }

                let ab = dst[3];
                let blended = blend_rgb_cpu(cb, cs, opts.blend_mode);
                let blended = [
                    blended[0].clamp(0.0, 1.0),
                    blended[1].clamp(0.0, 1.0),
                    blended[2].clamp(0.0, 1.0),
                ];

                let (out_rgb, out_a) = if opts.clip_to_below {
                    if ab > 1e-6 {
                        (
                            [
                                cb[0] * (1.0 - eff_alpha) + blended[0] * eff_alpha,
                                cb[1] * (1.0 - eff_alpha) + blended[1] * eff_alpha,
                                cb[2] * (1.0 - eff_alpha) + blended[2] * eff_alpha,
                            ],
                            ab,
                        )
                    } else {
                        ([0.0, 0.0, 0.0], 0.0)
                    }
                } else {
                    let oa = eff_alpha + ab * (1.0 - eff_alpha);
                    if oa > 1e-6 {
                        (
                            [
                                ((1.0 - ab) * eff_alpha * cs[0]
                                    + (1.0 - eff_alpha) * ab * cb[0]
                                    + eff_alpha * ab * blended[0])
                                    / oa,
                                ((1.0 - ab) * eff_alpha * cs[1]
                                    + (1.0 - eff_alpha) * ab * cb[1]
                                    + eff_alpha * ab * blended[1])
                                    / oa,
                                ((1.0 - ab) * eff_alpha * cs[2]
                                    + (1.0 - eff_alpha) * ab * cb[2]
                                    + eff_alpha * ab * blended[2])
                                    / oa,
                            ],
                            oa,
                        )
                    } else {
                        ([0.0, 0.0, 0.0], 0.0)
                    }
                };

                out_row[px] = f32_to_u8(out_rgb[0]);
                out_row[px + 1] = f32_to_u8(out_rgb[1]);
                out_row[px + 2] = f32_to_u8(out_rgb[2]);
                out_row[px + 3] = f32_to_u8(out_a);
            }
        });

    out
}

// ============================================================================
// Bounded External Image Layer Cache (<= 8 images)
// ============================================================================

/// Decoded RGBA8 external image entry stored inside [`ImageLayerCache`].
#[derive(Debug, Clone)]
pub struct CachedImageLayer {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ImageCacheKey {
    path: PathBuf,
    len: u64,
    mtime_nanos: u128,
}

/// Bounded LRU cache (`<= 8` entries) for decoded `ImageFile` & custom sky textures.
#[derive(Debug, Default)]
pub struct ImageLayerCache {
    entries: Vec<(ImageCacheKey, Arc<CachedImageLayer>)>,
}

impl ImageLayerCache {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Loads or retrieves a decoded RGBA8 image for `path`, validating `(path, len, mtime)`.
    pub fn get_or_load(&mut self, path: &Path) -> Option<Arc<CachedImageLayer>> {
        let meta = fs::metadata(path).ok()?;
        let len = meta.len();
        let mtime_nanos = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        let key = ImageCacheKey {
            path: path.to_path_buf(),
            len,
            mtime_nanos,
        };

        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            let entry = self.entries.remove(pos);
            let arc = Arc::clone(&entry.1);
            self.entries.push(entry);
            return Some(arc);
        }

        let dyn_img = image::open(path).ok()?;
        let rgba = dyn_img.to_rgba8();
        let (width, height) = rgba.dimensions();
        let cached = Arc::new(CachedImageLayer {
            width,
            height,
            rgba8: rgba.into_raw(),
        });

        if self.entries.len() >= IMAGE_CACHE_MAX_ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push((key, Arc::clone(&cached)));
        Some(cached)
    }
}

// ============================================================================
// Selection Engine
// ============================================================================

/// Boolean combination operation for [`SelectionState::combine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SelectionOp {
    Replace,
    Add,
    Subtract,
    Intersect,
}

/// Interactive raster selection mask with lasso, magic wand, feather, and morphology tools.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectionState {
    pub width: u32,
    pub height: u32,
    pub alpha_r8: Vec<u8>,
}

impl SelectionState {
    /// Creates an empty (all-zero) selection of dimensions `width x height`.
    pub fn empty(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            alpha_r8: vec![0; (width as usize).saturating_mul(height as usize)],
        }
    }

    /// Creates a full (all-255) selection of dimensions `width x height`.
    pub fn all(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            alpha_r8: vec![255; (width as usize).saturating_mul(height as usize)],
        }
    }

    /// Rasterizes a closed UV polygon via exact 4x-supersampled even-odd scanline fill with
    /// analytical horizontal edge anti-aliasing.
    pub fn from_lasso(width: u32, height: u32, polygon_uv: &[[f32; 2]]) -> Self {
        let mut sel = Self::empty(width, height);
        if width == 0 || height == 0 || polygon_uv.len() < 3 {
            return sel;
        }

        let w = width as usize;
        let h = height as usize;
        let wf = width as f32;
        let hf = height as f32;
        let pts: Vec<[f32; 2]> = polygon_uv.iter().map(|&[u, v]| [u * wf, v * hf]).collect();
        let n = pts.len();

        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &[_, y] in &pts {
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let y0 = (min_y.floor() as i32).clamp(0, h as i32) as usize;
        let y1 = (max_y.ceil() as i32).clamp(0, h as i32) as usize;

        const SUB_Y: usize = 4;
        let inv_sub = 1.0 / SUB_Y as f32;
        let mut row_cov = vec![0.0f32; w];
        let mut intersections: Vec<f32> = Vec::with_capacity(n);

        for y in y0..y1 {
            row_cov.fill(0.0);
            for sub in 0..SUB_Y {
                let sy = y as f32 + (sub as f32 + 0.5) * inv_sub;
                intersections.clear();
                for i in 0..n {
                    let a = pts[i];
                    let b = pts[(i + 1) % n];
                    if (a[1] <= sy && sy < b[1]) || (b[1] <= sy && sy < a[1]) {
                        let t = (sy - a[1]) / (b[1] - a[1]);
                        intersections.push(a[0] + t * (b[0] - a[0]));
                    }
                }
                intersections.sort_by(|a, b| a.total_cmp(b));
                for pair in intersections.as_chunks::<2>().0 {
                    let xl = pair[0].clamp(0.0, wf);
                    let xr = pair[1].clamp(0.0, wf);
                    if xr <= xl {
                        continue;
                    }
                    let ix0 = (xl.floor() as usize).min(w);
                    let ix1 = (xr.ceil() as usize).min(w);
                    for (x, cov) in row_cov.iter_mut().enumerate().take(ix1).skip(ix0) {
                        let px_l = x as f32;
                        let px_r = px_l + 1.0;
                        let overlap = (px_r.min(xr) - px_l.max(xl)).clamp(0.0, 1.0);
                        *cov += overlap * inv_sub;
                    }
                }
            }
            let row_out = &mut sel.alpha_r8[y * w..(y + 1) * w];
            for x in 0..w {
                row_out[x] = f32_to_u8(row_cov[x]);
            }
        }

        sel
    }

    /// Selects pixels matching the color at `seed_uv` within perceptual RGB `tolerance` (`0..=1`),
    /// either via 4-connected BFS flood fill (`contiguous == true`) or globally (`!contiguous`),
    /// with smooth edge falloff near the tolerance boundary.
    pub fn from_magic_wand(
        rgba8: &[u8],
        width: u32,
        height: u32,
        seed_uv: [f32; 2],
        tolerance: f32,
        contiguous: bool,
    ) -> Self {
        let mut sel = Self::empty(width, height);
        let pixel_count = (width as usize).saturating_mul(height as usize);
        if width == 0 || height == 0 || rgba8.len() < pixel_count * 4 {
            return sel;
        }

        let w = width as usize;
        let h = height as usize;
        let sx = ((seed_uv[0].clamp(0.0, 1.0) * width as f32).floor() as usize).min(w - 1);
        let sy = ((seed_uv[1].clamp(0.0, 1.0) * height as f32).floor() as usize).min(h - 1);
        let s_idx = (sy * w + sx) * 4;
        let seed_rgb = [rgba8[s_idx], rgba8[s_idx + 1], rgba8[s_idx + 2]];

        let tol = tolerance.clamp(0.0, 1.0);
        let hard = tol * 0.85;
        let soft = if tol <= 1e-6 {
            1e-5
        } else {
            (tol * 1.15).max(hard + 1e-4)
        };

        let eval_alpha = |idx: usize| -> u8 {
            let p = idx * 4;
            let dist = perceptual_rgb_distance(seed_rgb, [rgba8[p], rgba8[p + 1], rgba8[p + 2]]);
            if dist <= hard {
                255
            } else if dist >= soft {
                0
            } else {
                let t = ((soft - dist) / (soft - hard)).clamp(0.0, 1.0);
                let smooth = t * t * (3.0 - 2.0 * t);
                f32_to_u8(smooth)
            }
        };

        if contiguous {
            let mut visited = vec![false; pixel_count];
            let mut queue = VecDeque::new();
            let start = sy * w + sx;
            visited[start] = true;
            sel.alpha_r8[start] = 255;
            queue.push_back((sx, sy));

            while let Some((x, y)) = queue.pop_front() {
                let neighbors = [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx >= w || ny >= h {
                        continue;
                    }
                    let n_idx = ny * w + nx;
                    if visited[n_idx] {
                        continue;
                    }
                    visited[n_idx] = true;
                    let a = eval_alpha(n_idx);
                    if a > 0 {
                        sel.alpha_r8[n_idx] = a;
                        queue.push_back((nx, ny));
                    }
                }
            }
        } else {
            sel.alpha_r8
                .par_iter_mut()
                .enumerate()
                .for_each(|(idx, out)| {
                    *out = eval_alpha(idx);
                });
        }

        sel
    }

    /// Combines `other` into `self` using `op` (`Replace`, `Add`, `Subtract`, `Intersect`).
    pub fn combine(&mut self, other: &SelectionState, op: SelectionOp) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let other_buf = if other.width == self.width && other.height == self.height {
            std::borrow::Cow::Borrowed(other.alpha_r8.as_slice())
        } else if other.width > 0
            && other.height > 0
            && other.alpha_r8.len() == (other.width as usize) * (other.height as usize)
        {
            std::borrow::Cow::Owned(resample_r8_bilinear(
                &other.alpha_r8,
                other.width,
                other.height,
                self.width,
                self.height,
            ))
        } else {
            std::borrow::Cow::Owned(vec![0u8; self.alpha_r8.len()])
        };

        for (dst, &src) in self.alpha_r8.iter_mut().zip(other_buf.iter()) {
            *dst = match op {
                SelectionOp::Replace => src,
                SelectionOp::Add => (*dst).max(src),
                SelectionOp::Subtract => dst.saturating_sub(src),
                SelectionOp::Intersect => (*dst).min(src),
            };
        }
    }

    /// Inverts all selection mask values (`255 - alpha`).
    pub fn invert(&mut self) {
        for a in &mut self.alpha_r8 {
            *a = 255 - *a;
        }
    }

    /// Softens selection edges with a fast 3-pass separable box blur approximating a Gaussian of
    /// sigma `radius_px`.
    pub fn feather(&mut self, radius_px: f32) {
        if self.width == 0 || self.height == 0 || !radius_px.is_finite() || radius_px <= 0.25 {
            return;
        }
        gaussian_blur_r8_in_place(&mut self.alpha_r8, self.width, self.height, radius_px);
    }

    /// Morphologically expands (`delta_px > 0`, dilation) or contracts (`delta_px < 0`, erosion)
    /// the selection via exact O(W*H) separable monotonic-deque sliding min/max passes.
    pub fn expand_contract(&mut self, delta_px: i32) {
        if self.width == 0 || self.height == 0 || delta_px == 0 {
            return;
        }
        let radius = delta_px.unsigned_abs() as usize;
        let dilate = delta_px > 0;
        let w = self.width as usize;
        let h = self.height as usize;
        let mut tmp = vec![0u8; w * h];

        // Horizontal 1D pass
        tmp.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &self.alpha_r8[y * w..(y + 1) * w];
                sliding_morph_1d(src_row, dst_row, radius, dilate);
            });

        // Vertical 1D pass (parallel across columns with per-thread scratch buffer)
        let mut cols_out = vec![0u8; w * h];
        cols_out.par_chunks_exact_mut(h).enumerate().for_each_init(
            || vec![0u8; h],
            |col_in, (x, col_dst)| {
                for y in 0..h {
                    col_in[y] = tmp[y * w + x];
                }
                sliding_morph_1d(col_in, col_dst, radius, dilate);
            },
        );
        self.alpha_r8
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                for (x, dst) in dst_row.iter_mut().enumerate() {
                    *dst = cols_out[x * h + y];
                }
            });
    }

    /// Converts this selection into a non-destructive [`ComposeLayerMask`].
    pub fn to_layer_mask(&self) -> ComposeLayerMask {
        ComposeLayerMask::new(self.width, self.height, self.alpha_r8.clone())
    }

    /// Returns `true` when no pixel in the selection has non-zero alpha.
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0 || self.alpha_r8.iter().all(|&a| a == 0)
    }

    /// Creates an anti-aliased rectangular marquee selection from `rect_uv = [x0, y0, x1, y1]`
    /// with optional Gaussian feathering.
    pub fn from_rect_marquee(width: u32, height: u32, rect_uv: [f32; 4], feather_px: f32) -> Self {
        let mut sel = Self::empty(width, height);
        if width == 0 || height == 0 {
            return sel;
        }
        let w = width as usize;
        let wf = width as f32;
        let hf = height as f32;
        let x0 = rect_uv[0].min(rect_uv[2]).clamp(0.0, 1.0) * wf;
        let x1 = rect_uv[0].max(rect_uv[2]).clamp(0.0, 1.0) * wf;
        let y0 = rect_uv[1].min(rect_uv[3]).clamp(0.0, 1.0) * hf;
        let y1 = rect_uv[1].max(rect_uv[3]).clamp(0.0, 1.0) * hf;
        if x1 <= x0 || y1 <= y0 {
            return sel;
        }

        sel.alpha_r8
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let py0 = y as f32;
                let cov_y = ((py0 + 1.0).min(y1) - py0.max(y0)).clamp(0.0, 1.0);
                if cov_y <= 0.0 {
                    return;
                }
                for (x, out) in row.iter_mut().enumerate() {
                    let px0 = x as f32;
                    let cov_x = ((px0 + 1.0).min(x1) - px0.max(x0)).clamp(0.0, 1.0);
                    *out = f32_to_u8(cov_x * cov_y);
                }
            });

        if feather_px > 0.25 {
            sel.feather(feather_px);
        }
        sel
    }

    /// Creates an anti-aliased elliptical marquee selection inscribed in `rect_uv = [x0, y0, x1, y1]`
    /// with optional Gaussian feathering.
    pub fn from_ellipse_marquee(
        width: u32,
        height: u32,
        rect_uv: [f32; 4],
        feather_px: f32,
    ) -> Self {
        let mut sel = Self::empty(width, height);
        if width == 0 || height == 0 {
            return sel;
        }
        let w = width as usize;
        let wf = width as f32;
        let hf = height as f32;
        let x0 = rect_uv[0].min(rect_uv[2]).clamp(0.0, 1.0) * wf;
        let x1 = rect_uv[0].max(rect_uv[2]).clamp(0.0, 1.0) * wf;
        let y0 = rect_uv[1].min(rect_uv[3]).clamp(0.0, 1.0) * hf;
        let y1 = rect_uv[1].max(rect_uv[3]).clamp(0.0, 1.0) * hf;
        let rx = (x1 - x0) * 0.5;
        let ry = (y1 - y0) * 0.5;
        if rx <= 0.25 || ry <= 0.25 {
            return sel;
        }
        let cx = (x0 + x1) * 0.5;
        let cy = (y0 + y1) * 0.5;

        sel.alpha_r8
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let py = y as f32 + 0.5;
                let ny = (py - cy) / ry;
                let gy = ny / ry;
                for (x, out) in row.iter_mut().enumerate() {
                    let px = x as f32 + 0.5;
                    let nx = (px - cx) / rx;
                    let f = (nx * nx + ny * ny).sqrt() - 1.0;
                    let gx = nx / rx;
                    let g = (gx * gx + gy * gy).sqrt();
                    let sd = if g > 1e-6 { f / g } else { -rx.min(ry) };
                    *out = f32_to_u8(smoothstep(0.75, -0.75, sd));
                }
            });

        if feather_px > 0.25 {
            sel.feather(feather_px);
        }
        sel
    }

    /// Selects pixels globally by perceptual color distance from `target_rgb` using a smooth
    /// `fuzziness` (`0.01..=1.0`) falloff across the whole image.
    pub fn from_color_range(
        rgba8: &[u8],
        width: u32,
        height: u32,
        target_rgb: [u8; 3],
        fuzziness: f32,
    ) -> Self {
        let mut sel = Self::empty(width, height);
        let pixel_count = (width as usize).saturating_mul(height as usize);
        if width == 0 || height == 0 || rgba8.len() < pixel_count * 4 {
            return sel;
        }
        let fuzz = fuzziness.clamp(0.01, 1.0);
        let inner = fuzz * 0.35;

        sel.alpha_r8
            .par_iter_mut()
            .enumerate()
            .for_each(|(idx, out)| {
                let p = idx * 4;
                let dist =
                    perceptual_rgb_distance(target_rgb, [rgba8[p], rgba8[p + 1], rgba8[p + 2]]);
                let a = if dist <= inner {
                    1.0
                } else if dist >= fuzz {
                    0.0
                } else {
                    smoothstep(fuzz, inner, dist)
                };
                *out = f32_to_u8(a);
            });

        sel
    }

    /// Refines selection edges: smooths jagged boundaries, shifts edge in/out, applies feathering,
    /// and sharpens edge contrast via a midpoint S-curve.
    pub fn refine_edge(
        &mut self,
        smooth_px: f32,
        feather_px: f32,
        contrast: f32,
        shift_edge_px: i32,
    ) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        if smooth_px.is_finite() && smooth_px > 0.25 {
            gaussian_blur_r8_in_place(&mut self.alpha_r8, self.width, self.height, smooth_px);
        }
        if shift_edge_px != 0 {
            self.expand_contract(shift_edge_px);
        }
        if feather_px.is_finite() && feather_px > 0.25 {
            self.feather(feather_px);
        }
        if contrast.is_finite() && contrast.abs() > 1e-4 {
            let c = contrast.clamp(-1.0, 1.0);
            let gain = if c >= 0.0 {
                1.0 + c * 9.0
            } else {
                (1.0 + c).max(0.05)
            };
            self.alpha_r8.par_iter_mut().for_each(|a| {
                let v = f32::from(*a) / 255.0;
                let shaped = ((v - 0.5) * gain + 0.5).clamp(0.0, 1.0);
                // Smooth S-curve tightening for positive contrast to keep edges organic.
                let out = if c > 0.0 {
                    let s = shaped * shaped * (3.0 - 2.0 * shaped);
                    shaped * (1.0 - c * 0.5) + s * (c * 0.5)
                } else {
                    shaped
                };
                *a = f32_to_u8(out);
            });
        }
    }

    /// Pushes interior foreground colors outward onto semi-transparent fringe pixels (`mask` alpha
    /// between `0` and `255`) to eliminate background color halos on hair/foliage cutouts.
    pub fn decontaminate_edges(
        rgba8: &mut [u8],
        width: u32,
        height: u32,
        mask: &SelectionState,
        amount: f32,
    ) {
        let w = width as usize;
        let h = height as usize;
        let amt = amount.clamp(0.0, 1.0);
        if w == 0 || h == 0 || rgba8.len() != w * h * 4 || amt <= 1e-4 || mask.is_empty() {
            return;
        }
        let mask_buf = if mask.width == width && mask.height == height {
            std::borrow::Cow::Borrowed(mask.alpha_r8.as_slice())
        } else {
            std::borrow::Cow::Owned(resample_r8_bilinear(
                &mask.alpha_r8,
                mask.width,
                mask.height,
                width,
                height,
            ))
        };
        let snap = rgba8.to_vec();
        let wi = w as i32;
        let hi = h as i32;
        let search_r = 4i32;

        rgba8
            .par_chunks_exact_mut(w * 4)
            .enumerate()
            .for_each(|(y, out_row)| {
                let yi = y as i32;
                for x in 0..w {
                    let m = f32::from(mask_buf[y * w + x]) / 255.0;
                    if m <= 0.01 || m >= 0.98 {
                        continue;
                    }
                    let xi = x as i32;
                    let mut sum = [0.0f32; 3];
                    let mut w_sum = 0.0f32;

                    for dy in -search_r..=search_r {
                        let ny = yi + dy;
                        if ny < 0 || ny >= hi {
                            continue;
                        }
                        for dx in -search_r..=search_r {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = xi + dx;
                            if nx < 0 || nx >= wi {
                                continue;
                            }
                            let n_idx = ny as usize * w + nx as usize;
                            let nm = f32::from(mask_buf[n_idx]) / 255.0;
                            if nm > m + 0.08 && nm >= 0.7 {
                                let d2 = (dx * dx + dy * dy) as f32;
                                let wt = (nm - m) / (d2 + 0.5);
                                let p = n_idx * 4;
                                sum[0] += f32::from(snap[p]) / 255.0 * wt;
                                sum[1] += f32::from(snap[p + 1]) / 255.0 * wt;
                                sum[2] += f32::from(snap[p + 2]) / 255.0 * wt;
                                w_sum += wt;
                            }
                        }
                    }

                    if w_sum > 1e-6 {
                        let fg = [sum[0] / w_sum, sum[1] / w_sum, sum[2] / w_sum];
                        let blend = (amt * (1.0 - m)).clamp(0.0, 1.0);
                        let px = x * 4;
                        for c in 0..3 {
                            let orig = f32::from(snap[(y * w + x) * 4 + c]) / 255.0;
                            out_row[px + c] = f32_to_u8(orig * (1.0 - blend) + fg[c] * blend);
                        }
                    }
                }
            });
    }

    /// Returns a copy of this selection transformed by `transform` via bilinear inverse mapping.
    pub fn transform(&self, transform: &LayerTransform) -> Self {
        if self.width == 0 || self.height == 0 || transform.is_identity() {
            return self.clone();
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let mut out = vec![0u8; w * h];
        out.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let dv = (y as f32 + 0.5) / self.height as f32;
                for (x, dst) in row.iter_mut().enumerate() {
                    let du = (x as f32 + 0.5) / self.width as f32;
                    let [su, sv] = transform.inverse_map_uv([du, dv]);
                    if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                        *dst = f32_to_u8(sample_bilinear_r8(
                            &self.alpha_r8,
                            self.width,
                            self.height,
                            su,
                            sv,
                        ));
                    }
                }
            });
        Self {
            width: self.width,
            height: self.height,
            alpha_r8: out,
        }
    }
}

/// Morphologically dilates (`dilate == true`) or erodes (`dilate == false`) an R8 buffer
/// with support for smooth fractional `radius_px`.
fn morph_r8_fractional(
    src: &[u8],
    width: u32,
    height: u32,
    radius_px: f32,
    dilate: bool,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || src.len() != w * h || !radius_px.is_finite() || radius_px <= 1e-4 {
        return src.to_vec();
    }
    let r_clamped = radius_px.clamp(0.0, 128.0);
    let r_lo = r_clamped.floor() as usize;
    let r_hi = r_clamped.ceil() as usize;
    let frac = r_clamped - r_lo as f32;

    let run_int = |r: usize| -> Vec<u8> {
        if r == 0 {
            return src.to_vec();
        }
        let mut tmp = vec![0u8; w * h];
        tmp.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &src[y * w..(y + 1) * w];
                sliding_morph_1d(src_row, dst_row, r, dilate);
            });
        let mut cols_t = vec![0u8; w * h];
        cols_t
            .par_chunks_exact_mut(h)
            .enumerate()
            .for_each(|(x, col_out)| {
                let mut col_in = vec![0u8; h];
                for y in 0..h {
                    col_in[y] = tmp[y * w + x];
                }
                sliding_morph_1d(&col_in, col_out, r, dilate);
            });
        let mut out = vec![0u8; w * h];
        out.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, out_row)| {
                for (x, dst) in out_row.iter_mut().enumerate() {
                    *dst = cols_t[x * h + y];
                }
            });
        out
    };

    if r_lo == r_hi || frac <= 1e-4 {
        return run_int(r_lo);
    }
    let lo_buf = run_int(r_lo);
    let hi_buf = run_int(r_hi);
    lo_buf
        .par_iter()
        .zip(hi_buf.par_iter())
        .map(|(&a, &b)| {
            let v = f32::from(a) * (1.0 - frac) + f32::from(b) * frac;
            v.round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

#[inline]
fn perceptual_rgb_distance(a: [u8; 3], b: [u8; 3]) -> f32 {
    let dr = (f32::from(a[0]) - f32::from(b[0])) / 255.0;
    let dg = (f32::from(a[1]) - f32::from(b[1])) / 255.0;
    let db = (f32::from(a[2]) - f32::from(b[2])) / 255.0;
    let r_mean = 0.5 * (f32::from(a[0]) + f32::from(b[0])) / 255.0;
    let wr = 2.0 + r_mean;
    let wg = 4.0;
    let wb = 3.0 - r_mean;
    ((wr * dr * dr + wg * dg * dg + wb * db * db) / 9.0).sqrt()
}

fn sliding_morph_1d(src: &[u8], dst: &mut [u8], radius: usize, dilate: bool) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(radius * 2 + 2);
    let r = radius.min(n.saturating_sub(1));

    // Preload initial window [0..=r]
    for i in 0..=r {
        let val = src[i];
        while let Some(&back) = dq.back() {
            if (dilate && src[back] <= val) || (!dilate && src[back] >= val) {
                dq.pop_back();
            } else {
                break;
            }
        }
        dq.push_back(i);
    }

    for (i, dst_val) in dst.iter_mut().enumerate().take(n) {
        if i > 0 {
            let enter = i + r;
            if enter < n {
                let val = src[enter];
                while let Some(&back) = dq.back() {
                    if (dilate && src[back] <= val) || (!dilate && src[back] >= val) {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(enter);
            }
            if let Some(&front) = dq.front()
                && i > r
                && front < i - r
            {
                dq.pop_front();
            }
        }
        *dst_val = src[*dq.front().expect("monotonic deque non-empty")];
    }
}

fn resample_r8_bilinear(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let w = dw as usize;
    let h = dh as usize;
    let mut out = vec![0u8; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / dh as f32;
            for (x, dst) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) / dw as f32;
                *dst = f32_to_u8(sample_bilinear_r8(src, sw, sh, u, v));
            }
        });
    out
}

// ============================================================================
// Fast O(N) 3-Pass Separable Box-Gaussian Blur (R8 & RGBA8)
// ============================================================================

fn boxes_for_gauss(sigma: f32, n: usize) -> [usize; 3] {
    let w_ideal = ((12.0 * sigma * sigma / n as f32) + 1.0).sqrt();
    let mut wl = w_ideal.floor() as usize;
    if wl.is_multiple_of(2) {
        wl = wl.saturating_sub(1);
    }
    let wl = wl.max(1);
    let wu = wl + 2;
    let m_ideal =
        (12.0 * sigma * sigma - (n * wl * wl) as f32 - (4 * n * wl) as f32 - (3 * n) as f32)
            / (-4.0 * wl as f32 - 4.0);
    let m = (m_ideal.round() as isize).clamp(0, n as isize) as usize;
    [
        if 0 < m { wl } else { wu },
        if 1 < m { wl } else { wu },
        if 2 < m { wl } else { wu },
    ]
}

/// In-place ping-pong R8 separable box blur pass:
/// horizontal blur writes `a -> b`, then a 64-column tiled vertical sliding window writes `b -> a`
/// with zero temporary full-resolution allocations.
fn box_blur_r8_pass(a: &mut [u8], b: &mut [u8], width: usize, height: usize, radius: usize) {
    if radius == 0 || width == 0 || height == 0 {
        return;
    }
    let inv = 1.0 / (2 * radius + 1) as f32;

    // Horizontal pass: a -> b (parallel over rows)
    b.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &a[y * width..(y + 1) * width];
            let first = f32::from(in_row[0]);
            let last = f32::from(in_row[width - 1]);
            let mut acc = first * (radius + 1) as f32;
            for i in 1..=radius {
                acc += f32::from(in_row[i.min(width - 1)]);
            }
            for (x, out_px) in out_row.iter_mut().enumerate().take(width) {
                *out_px = (acc * inv).round().clamp(0.0, 255.0) as u8;
                let add_x = x + radius + 1;
                let sub_x = x as isize - radius as isize;
                let add_v = if add_x < width {
                    f32::from(in_row[add_x])
                } else {
                    last
                };
                let sub_v = if sub_x >= 0 {
                    f32::from(in_row[sub_x as usize])
                } else {
                    first
                };
                acc += add_v - sub_v;
            }
        });

    // Vertical pass: b -> a directly via 64-column tiled sliding window (parallel over row bands)
    const COL_TILE: usize = 64;
    let band_rows = height.div_ceil(rayon::current_num_threads().max(1)).max(64);
    let hi_lim = height as isize - 1;

    a.par_chunks_mut(band_rows * width)
        .enumerate()
        .for_each(|(band_idx, a_band)| {
            let y0 = band_idx * band_rows;
            let rows_in_band = a_band.len() / width;
            let y1 = y0 + rows_in_band;
            let lo = y0 as isize - radius as isize;
            let hi = y0 as isize + radius as isize;
            let first_cnt = (-lo).max(0) as f32;
            let last_cnt = (hi - hi_lim).max(0) as f32;
            let r_start = lo.max(0) as usize;
            let r_end = hi.min(hi_lim) as usize;

            for x0 in (0..width).step_by(COL_TILE) {
                let tile_w = (width - x0).min(COL_TILE);
                let mut acc = [0.0f32; COL_TILE];

                if first_cnt > 0.0 {
                    let row0 = &b[x0..x0 + tile_w];
                    for k in 0..tile_w {
                        acc[k] += f32::from(row0[k]) * first_cnt;
                    }
                }
                for ry in r_start..=r_end {
                    let row = &b[ry * width + x0..ry * width + x0 + tile_w];
                    for k in 0..tile_w {
                        acc[k] += f32::from(row[k]);
                    }
                }
                if last_cnt > 0.0 {
                    let row_last =
                        &b[(height - 1) * width + x0..(height - 1) * width + x0 + tile_w];
                    for k in 0..tile_w {
                        acc[k] += f32::from(row_last[k]) * last_cnt;
                    }
                }

                for y in y0..y1 {
                    let dst_off = (y - y0) * width + x0;
                    let dst_slice = &mut a_band[dst_off..dst_off + tile_w];
                    for k in 0..tile_w {
                        dst_slice[k] = (acc[k] * inv).round().clamp(0.0, 255.0) as u8;
                    }
                    if y + 1 < y1 {
                        let add_y = (y + radius + 1).min(height - 1);
                        let sub_y = (y as isize - radius as isize).max(0) as usize;
                        let add_row = &b[add_y * width + x0..add_y * width + x0 + tile_w];
                        let sub_row = &b[sub_y * width + x0..sub_y * width + x0 + tile_w];
                        for k in 0..tile_w {
                            acc[k] += f32::from(add_row[k]) - f32::from(sub_row[k]);
                        }
                    }
                }
            }
        });
}

fn gaussian_blur_r8_in_place(alpha: &mut [u8], width: u32, height: u32, sigma: f32) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || alpha.len() != w * h || !sigma.is_finite() || sigma <= 0.25 {
        return;
    }
    let boxes = boxes_for_gauss(sigma.clamp(0.25, 250.0), 3);
    let mut scratch = vec![0u8; w * h];
    box_blur_r8_pass(alpha, &mut scratch, w, h, (boxes[0] - 1) / 2);
    box_blur_r8_pass(alpha, &mut scratch, w, h, (boxes[1] - 1) / 2);
    box_blur_r8_pass(alpha, &mut scratch, w, h, (boxes[2] - 1) / 2);
}

/// In-place ping-pong RGBA f32 separable box blur pass:
/// horizontal blur writes `a -> b`, and a 64-column tiled vertical sliding window writes `b -> a`
/// directly — zero full-resolution `tmp` or `cols_t` allocations (halves peak 45 MP blur RAM).
fn box_blur_rgba_f32_pass(
    a: &mut [[f32; 4]],
    b: &mut [[f32; 4]],
    width: usize,
    height: usize,
    radius: usize,
) {
    if radius == 0 || width == 0 || height == 0 {
        return;
    }
    let inv = 1.0 / (2 * radius + 1) as f32;

    // Horizontal pass: a -> b
    b.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &a[y * width..(y + 1) * width];
            let first = in_row[0];
            let last = in_row[width - 1];
            let mut acc = [
                first[0] * (radius + 1) as f32,
                first[1] * (radius + 1) as f32,
                first[2] * (radius + 1) as f32,
                first[3] * (radius + 1) as f32,
            ];
            for i in 1..=radius {
                let p = in_row[i.min(width - 1)];
                for c in 0..4 {
                    acc[c] += p[c];
                }
            }
            for (x, out_px) in out_row.iter_mut().enumerate().take(width) {
                *out_px = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
                let add_x = x + radius + 1;
                let sub_x = x as isize - radius as isize;
                let add_p = if add_x < width { in_row[add_x] } else { last };
                let sub_p = if sub_x >= 0 {
                    in_row[sub_x as usize]
                } else {
                    first
                };
                for c in 0..4 {
                    acc[c] += add_p[c] - sub_p[c];
                }
            }
        });

    // Vertical pass: b -> a directly via 64-column tiled sliding window (parallel over row bands)
    const COL_TILE: usize = 64;
    let band_rows = height.div_ceil(rayon::current_num_threads().max(1)).max(64);
    let hi_lim = height as isize - 1;

    a.par_chunks_mut(band_rows * width)
        .enumerate()
        .for_each(|(band_idx, a_band)| {
            let y0 = band_idx * band_rows;
            let rows_in_band = a_band.len() / width;
            let y1 = y0 + rows_in_band;
            let lo = y0 as isize - radius as isize;
            let hi = y0 as isize + radius as isize;
            let first_cnt = (-lo).max(0) as f32;
            let last_cnt = (hi - hi_lim).max(0) as f32;
            let r_start = lo.max(0) as usize;
            let r_end = hi.min(hi_lim) as usize;

            for x0 in (0..width).step_by(COL_TILE) {
                let tile_w = (width - x0).min(COL_TILE);
                let mut acc = [[0.0f32; 4]; COL_TILE];

                if first_cnt > 0.0 {
                    let row0 = &b[x0..x0 + tile_w];
                    for k in 0..tile_w {
                        for c in 0..4 {
                            acc[k][c] += row0[k][c] * first_cnt;
                        }
                    }
                }
                for ry in r_start..=r_end {
                    let row = &b[ry * width + x0..ry * width + x0 + tile_w];
                    for k in 0..tile_w {
                        for c in 0..4 {
                            acc[k][c] += row[k][c];
                        }
                    }
                }
                if last_cnt > 0.0 {
                    let row_last =
                        &b[(height - 1) * width + x0..(height - 1) * width + x0 + tile_w];
                    for k in 0..tile_w {
                        for c in 0..4 {
                            acc[k][c] += row_last[k][c] * last_cnt;
                        }
                    }
                }

                for y in y0..y1 {
                    let dst_off = (y - y0) * width + x0;
                    let dst_slice = &mut a_band[dst_off..dst_off + tile_w];
                    for k in 0..tile_w {
                        dst_slice[k] = [
                            acc[k][0] * inv,
                            acc[k][1] * inv,
                            acc[k][2] * inv,
                            acc[k][3] * inv,
                        ];
                    }
                    if y + 1 < y1 {
                        let add_y = (y + radius + 1).min(height - 1);
                        let sub_y = (y as isize - radius as isize).max(0) as usize;
                        let add_row = &b[add_y * width + x0..add_y * width + x0 + tile_w];
                        let sub_row = &b[sub_y * width + x0..sub_y * width + x0 + tile_w];
                        for k in 0..tile_w {
                            for c in 0..4 {
                                acc[k][c] += add_row[k][c] - sub_row[k][c];
                            }
                        }
                    }
                }
            }
        });
}

fn gaussian_blur_rgba_f32(
    rgba: &[u8],
    width: usize,
    height: usize,
    sigma: f32,
    premultiply_alpha: bool,
) -> Vec<[f32; 4]> {
    let count = width * height;
    let mut a = vec![[0.0f32; 4]; count];
    a.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let p = i * 4;
        let r = f32::from(rgba[p]) / 255.0;
        let g = f32::from(rgba[p + 1]) / 255.0;
        let b = f32::from(rgba[p + 2]) / 255.0;
        let al = f32::from(rgba[p + 3]) / 255.0;
        if premultiply_alpha {
            *dst = [r * al, g * al, b * al, al];
        } else {
            *dst = [r, g, b, al];
        }
    });
    if !sigma.is_finite() || sigma <= 0.25 {
        return a;
    }
    let boxes = boxes_for_gauss(sigma.clamp(0.25, 250.0), 3);
    let mut b = vec![[0.0f32; 4]; count];
    box_blur_rgba_f32_pass(&mut a, &mut b, width, height, (boxes[0] - 1) / 2);
    box_blur_rgba_f32_pass(&mut a, &mut b, width, height, (boxes[1] - 1) / 2);
    box_blur_rgba_f32_pass(&mut a, &mut b, width, height, (boxes[2] - 1) / 2);
    a
}

// ============================================================================
// Smart Filter Engine
// ============================================================================

/// Applies a non-destructive [`SmartFilter`] in-place to an `RGBA8` layer buffer.
pub fn apply_smart_filter(rgba: &mut [u8], width: u32, height: u32, filter: &SmartFilter) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return;
    }

    match *filter {
        SmartFilter::GaussianBlur { radius_px } => {
            if !radius_px.is_finite() || radius_px <= 0.1 {
                return;
            }
            let blurred = gaussian_blur_rgba_f32(rgba, w, h, radius_px, true);
            rgba.par_chunks_exact_mut(4)
                .zip(blurred.par_iter())
                .for_each(|(dst, p)| {
                    let a = p[3].clamp(0.0, 1.0);
                    if a > 1e-5 {
                        dst[0] = f32_to_u8(p[0] / a);
                        dst[1] = f32_to_u8(p[1] / a);
                        dst[2] = f32_to_u8(p[2] / a);
                        dst[3] = f32_to_u8(a);
                    } else {
                        dst.copy_from_slice(&[0, 0, 0, 0]);
                    }
                });
        }
        SmartFilter::MotionBlur {
            radius_px,
            angle_deg,
        } => {
            if !radius_px.is_finite() || radius_px <= 0.1 {
                return;
            }
            let src = rgba.to_vec();
            let rad = angle_deg.to_radians();
            let dir_x = rad.cos();
            let dir_y = rad.sin();
            let r = radius_px.clamp(0.5, 256.0);
            let taps = (r.ceil() as i32 * 2 + 1).clamp(3, 65);
            let half = (taps - 1) as f32 * 0.5;
            let inv_w = 1.0 / width as f32;
            let inv_h = 1.0 / height as f32;

            rgba.par_chunks_exact_mut(w * 4)
                .enumerate()
                .for_each(|(y, out_row)| {
                    for x in 0..w {
                        let mut acc = [0.0f32; 4];
                        for t in 0..taps {
                            let off = (t as f32 - half) / half.max(1.0) * r;
                            let su = ((x as f32 + 0.5 + dir_x * off) * inv_w).clamp(0.0, 1.0);
                            let sv = ((y as f32 + 0.5 + dir_y * off) * inv_h).clamp(0.0, 1.0);
                            let s = sample_bilinear_rgba8(&src, width, height, su, sv);
                            acc[0] += s[0] * s[3];
                            acc[1] += s[1] * s[3];
                            acc[2] += s[2] * s[3];
                            acc[3] += s[3];
                        }
                        let inv_t = 1.0 / taps as f32;
                        let a = (acc[3] * inv_t).clamp(0.0, 1.0);
                        let px = x * 4;
                        if a > 1e-5 {
                            out_row[px] = f32_to_u8((acc[0] * inv_t) / a);
                            out_row[px + 1] = f32_to_u8((acc[1] * inv_t) / a);
                            out_row[px + 2] = f32_to_u8((acc[2] * inv_t) / a);
                            out_row[px + 3] = f32_to_u8(a);
                        } else {
                            out_row[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                        }
                    }
                });
        }
        SmartFilter::RadialBlur {
            strength,
            center_uv,
        } => {
            if !strength.is_finite() || strength <= 1e-4 {
                return;
            }
            let src = rgba.to_vec();
            let s_clamped = strength.clamp(0.0, 1.0);
            let taps = 17usize;
            let max_zoom = 0.22 * s_clamped;

            rgba.par_chunks_exact_mut(w * 4)
                .enumerate()
                .for_each(|(y, out_row)| {
                    let v = (y as f32 + 0.5) / height as f32;
                    let dv = v - center_uv[1];
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / width as f32;
                        let du = u - center_uv[0];
                        let mut acc = [0.0f32; 4];
                        for t in 0..taps {
                            let frac = t as f32 / (taps - 1) as f32;
                            let su = (u - du * (frac * max_zoom)).clamp(0.0, 1.0);
                            let sv = (v - dv * (frac * max_zoom)).clamp(0.0, 1.0);
                            let s = sample_bilinear_rgba8(&src, width, height, su, sv);
                            acc[0] += s[0] * s[3];
                            acc[1] += s[1] * s[3];
                            acc[2] += s[2] * s[3];
                            acc[3] += s[3];
                        }
                        let inv_t = 1.0 / taps as f32;
                        let a = (acc[3] * inv_t).clamp(0.0, 1.0);
                        let px = x * 4;
                        if a > 1e-5 {
                            out_row[px] = f32_to_u8((acc[0] * inv_t) / a);
                            out_row[px + 1] = f32_to_u8((acc[1] * inv_t) / a);
                            out_row[px + 2] = f32_to_u8((acc[2] * inv_t) / a);
                            out_row[px + 3] = f32_to_u8(a);
                        } else {
                            out_row[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                        }
                    }
                });
        }
        SmartFilter::HighPass { radius_px } => {
            let r = radius_px.clamp(0.25, 250.0);
            let blurred = gaussian_blur_rgba_f32(rgba, w, h, r, false);
            rgba.par_chunks_exact_mut(4)
                .zip(blurred.par_iter())
                .for_each(|(px, blur)| {
                    for c in 0..3 {
                        let orig = f32::from(px[c]) / 255.0;
                        px[c] = f32_to_u8(0.5 + (orig - blur[c]));
                    }
                });
        }
        SmartFilter::UnsharpMask {
            amount,
            radius_px,
            threshold,
        } => {
            if !amount.is_finite() || amount.abs() <= 1e-5 || radius_px <= 0.1 {
                return;
            }
            let r = radius_px.clamp(0.25, 250.0);
            let thr = threshold.clamp(0.0, 1.0);
            let blurred = gaussian_blur_rgba_f32(rgba, w, h, r, false);
            rgba.par_chunks_exact_mut(4)
                .zip(blurred.par_iter())
                .for_each(|(px, blur)| {
                    for c in 0..3 {
                        let orig = f32::from(px[c]) / 255.0;
                        let diff = orig - blur[c];
                        if diff.abs() >= thr {
                            px[c] = f32_to_u8(orig + amount * diff);
                        }
                    }
                });
        }
        SmartFilter::SurfaceBlur {
            radius_px,
            threshold,
        } => {
            if !radius_px.is_finite() || radius_px <= 0.25 {
                return;
            }
            let src = rgba.to_vec();
            let rad_f = radius_px.clamp(1.0, 48.0);
            let step = (rad_f / 6.0).ceil().max(1.0) as i32;
            let k_rad = (rad_f / step as f32).round().clamp(1.0, 6.0) as i32;
            let sigma_s = (rad_f * 0.65).max(0.5);
            let inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s);
            let sigma_r = threshold.clamp(0.01, 1.0);
            let inv_2r2 = 1.0 / (2.0 * sigma_r * sigma_r);
            let wi = w as i32;
            let hi = h as i32;

            rgba.par_chunks_exact_mut(w * 4)
                .enumerate()
                .for_each(|(y, out_row)| {
                    let yi = y as i32;
                    for x in 0..w {
                        let xi = x as i32;
                        let c_idx = (y * w + x) * 4;
                        let cr = f32::from(src[c_idx]) / 255.0;
                        let cg = f32::from(src[c_idx + 1]) / 255.0;
                        let cb = f32::from(src[c_idx + 2]) / 255.0;

                        let mut sum = [0.0f32; 3];
                        let mut w_sum = 0.0f32;

                        for ky in -k_rad..=k_rad {
                            let dy = ky * step;
                            let ny = (yi + dy).clamp(0, hi - 1) as usize;
                            let dy2 = (dy * dy) as f32;
                            for kx in -k_rad..=k_rad {
                                let dx = kx * step;
                                let nx = (xi + dx).clamp(0, wi - 1) as usize;
                                let n_idx = (ny * w + nx) * 4;
                                let nr = f32::from(src[n_idx]) / 255.0;
                                let ng = f32::from(src[n_idx + 1]) / 255.0;
                                let nb = f32::from(src[n_idx + 2]) / 255.0;

                                let dist2 =
                                    (nr - cr).powi(2) + (ng - cg).powi(2) + (nb - cb).powi(2);
                                let sp = (-((dx * dx) as f32 + dy2) * inv_2s2).exp();
                                let rg = (-dist2 * inv_2r2).exp();
                                let wt = sp * rg;
                                sum[0] += nr * wt;
                                sum[1] += ng * wt;
                                sum[2] += nb * wt;
                                w_sum += wt;
                            }
                        }

                        let px = x * 4;
                        let inv_w = 1.0 / w_sum.max(1e-6);
                        out_row[px] = f32_to_u8(sum[0] * inv_w);
                        out_row[px + 1] = f32_to_u8(sum[1] * inv_w);
                        out_row[px + 2] = f32_to_u8(sum[2] * inv_w);
                        out_row[px + 3] = src[c_idx + 3];
                    }
                });
        }
    }
}

// ============================================================================
// Layer Styles / Effects Engine (Drop Shadow, Glows, Stroke, Color Overlay)
// ============================================================================

/// Renders non-destructive [`LayerEffects`] (`DropShadow`, `OuterGlow`, `InnerGlow`, `Stroke`,
/// `ColorOverlay`) around a layer buffer while scaling **only** the interior layer pixels by
/// `fill_opacity` so effects remain at their own full opacity.
///
/// The returned RGBA8 buffer should then be composited onto the canvas with the layer's master
/// `opacity` and `fill_opacity = 1.0`.
pub fn apply_layer_effects(
    layer_rgba: &[u8],
    width: u32,
    height: u32,
    effects: &LayerEffects,
    fill_opacity: f32,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let count = w.saturating_mul(h);
    if count == 0 || layer_rgba.len() != count * 4 {
        return layer_rgba.to_vec();
    }
    let fill_op = fill_opacity.clamp(0.0, 1.0);
    if effects.is_empty() {
        if (fill_op - 1.0).abs() <= 1e-6 {
            return layer_rgba.to_vec();
        }
        let mut out = layer_rgba.to_vec();
        out.par_chunks_exact_mut(4).for_each(|px| {
            let a = (f32::from(px[3]) / 255.0) * fill_op;
            px[3] = f32_to_u8(a);
        });
        return out;
    }

    let orig_alpha: Vec<u8> = layer_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| px[3])
        .collect();

    // Precompute Drop Shadow alpha map (shifted + spread + blurred).
    let drop_shadow_map: Option<Vec<u8>> =
        if effects.drop_shadow.enabled && effects.drop_shadow.opacity > 1e-5 {
            let mut m = if effects.drop_shadow.spread_px > 0.1 {
                morph_r8_fractional(
                    &orig_alpha,
                    width,
                    height,
                    effects.drop_shadow.spread_px,
                    true,
                )
            } else {
                orig_alpha.clone()
            };
            if effects.drop_shadow.blur_px > 0.25 {
                gaussian_blur_r8_in_place(&mut m, width, height, effects.drop_shadow.blur_px);
            }
            Some(m)
        } else {
            None
        };

    // Precompute Outer Glow alpha map (centered spread + blur).
    let outer_glow_map: Option<Vec<u8>> =
        if effects.outer_glow.enabled && effects.outer_glow.opacity > 1e-5 {
            let mut m = if effects.outer_glow.spread_px > 0.1 {
                morph_r8_fractional(
                    &orig_alpha,
                    width,
                    height,
                    effects.outer_glow.spread_px,
                    true,
                )
            } else {
                orig_alpha.clone()
            };
            if effects.outer_glow.blur_px > 0.25 {
                gaussian_blur_r8_in_place(&mut m, width, height, effects.outer_glow.blur_px);
            }
            Some(m)
        } else {
            None
        };

    // Precompute Inner Glow blurred inverted-alpha map (clipped inside orig_alpha).
    let inner_glow_map: Option<Vec<u8>> =
        if effects.inner_glow.enabled && effects.inner_glow.opacity > 1e-5 {
            let mut inv: Vec<u8> = orig_alpha.iter().map(|&a| 255 - a).collect();
            if effects.inner_glow.blur_px > 0.25 {
                gaussian_blur_r8_in_place(&mut inv, width, height, effects.inner_glow.blur_px);
            }
            Some(inv)
        } else {
            None
        };

    // Precompute Stroke dilated alpha map (outline = dilated - orig).
    let stroke_map: Option<Vec<u8>> =
        if effects.stroke.enabled && effects.stroke.width_px > 0.1 && effects.stroke.opacity > 1e-5
        {
            Some(morph_r8_fractional(
                &orig_alpha,
                width,
                height,
                effects.stroke.width_px,
                true,
            ))
        } else {
            None
        };

    let ds = effects.drop_shadow;
    let og = effects.outer_glow;
    let ig = effects.inner_glow;
    let st = effects.stroke;
    let co = effects.color_overlay;
    let wf = width as f32;
    let hf = height as f32;

    let mut out = vec![0u8; count * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            for x in 0..w {
                let idx = y * w + x;
                let p = idx * 4;
                let mut col = [0.0f32; 4];

                // 1. Drop Shadow behind layer
                if let Some(ds_map) = &drop_shadow_map {
                    let sx = x as f32 + 0.5 - ds.offset_px[0];
                    let sy = y as f32 + 0.5 - ds.offset_px[1];
                    if sx >= 0.0 && sx <= wf && sy >= 0.0 && sy <= hf {
                        let a_map = sample_bilinear_r8(ds_map, width, height, sx / wf, sy / hf);
                        let a =
                            (a_map * ds.color_rgba[3].clamp(0.0, 1.0) * ds.opacity.clamp(0.0, 1.0))
                                .clamp(0.0, 1.0);
                        if a > 1e-5 {
                            col = composite_over_rgba(
                                col,
                                [
                                    ds.color_rgba[0].clamp(0.0, 1.0),
                                    ds.color_rgba[1].clamp(0.0, 1.0),
                                    ds.color_rgba[2].clamp(0.0, 1.0),
                                    a,
                                ],
                            );
                        }
                    }
                }

                // 2. Outer Glow behind layer
                if let Some(og_map) = &outer_glow_map {
                    let a_map = f32::from(og_map[idx]) / 255.0;
                    let a = (a_map * og.color_rgba[3].clamp(0.0, 1.0) * og.opacity.clamp(0.0, 1.0))
                        .clamp(0.0, 1.0);
                    if a > 1e-5 {
                        col = composite_over_rgba(
                            col,
                            [
                                og.color_rgba[0].clamp(0.0, 1.0),
                                og.color_rgba[1].clamp(0.0, 1.0),
                                og.color_rgba[2].clamp(0.0, 1.0),
                                a,
                            ],
                        );
                    }
                }

                // 3. Layer interior (scaled by fill_opacity) + Color Overlay
                let orig_a = f32::from(orig_alpha[idx]) / 255.0;
                if orig_a > 1e-5 {
                    let orig_rgb = [
                        f32::from(layer_rgba[p]) / 255.0,
                        f32::from(layer_rgba[p + 1]) / 255.0,
                        f32::from(layer_rgba[p + 2]) / 255.0,
                    ];
                    let co_a = if co.enabled && co.opacity > 1e-5 {
                        (co.color_rgba[3].clamp(0.0, 1.0) * co.opacity.clamp(0.0, 1.0))
                            .clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let body_weight = fill_op + co_a * (1.0 - fill_op);
                    if body_weight > 1e-5 {
                        let body_rgb = if co_a > 1e-5 {
                            let inv = 1.0 / body_weight;
                            [
                                (co.color_rgba[0].clamp(0.0, 1.0) * co_a
                                    + orig_rgb[0] * fill_op * (1.0 - co_a))
                                    * inv,
                                (co.color_rgba[1].clamp(0.0, 1.0) * co_a
                                    + orig_rgb[1] * fill_op * (1.0 - co_a))
                                    * inv,
                                (co.color_rgba[2].clamp(0.0, 1.0) * co_a
                                    + orig_rgb[2] * fill_op * (1.0 - co_a))
                                    * inv,
                            ]
                        } else {
                            orig_rgb
                        };
                        col = composite_over_rgba(
                            col,
                            [body_rgb[0], body_rgb[1], body_rgb[2], orig_a * body_weight],
                        );
                    }
                }

                // 4. Inner Glow clipped strictly inside layer's original alpha
                if let Some(ig_map) = &inner_glow_map
                    && orig_a > 1e-5
                {
                    let inv_blur = f32::from(ig_map[idx]) / 255.0;
                    let a = (inv_blur
                        * orig_a
                        * ig.color_rgba[3].clamp(0.0, 1.0)
                        * ig.opacity.clamp(0.0, 1.0))
                    .clamp(0.0, 1.0);
                    if a > 1e-5 {
                        col = composite_over_rgba(
                            col,
                            [
                                ig.color_rgba[0].clamp(0.0, 1.0),
                                ig.color_rgba[1].clamp(0.0, 1.0),
                                ig.color_rgba[2].clamp(0.0, 1.0),
                                a,
                            ],
                        );
                    }
                }

                // 5. Stroke outline (morphological dilated alpha minus interior alpha)
                if let Some(st_map) = &stroke_map {
                    let dilated_a = f32::from(st_map[idx]) / 255.0;
                    let outline_a = (dilated_a - orig_a).clamp(0.0, 1.0);
                    let a =
                        (outline_a * st.color_rgba[3].clamp(0.0, 1.0) * st.opacity.clamp(0.0, 1.0))
                            .clamp(0.0, 1.0);
                    if a > 1e-5 {
                        col = composite_over_rgba(
                            col,
                            [
                                st.color_rgba[0].clamp(0.0, 1.0),
                                st.color_rgba[1].clamp(0.0, 1.0),
                                st.color_rgba[2].clamp(0.0, 1.0),
                                a,
                            ],
                        );
                    }
                }

                let px = x * 4;
                out_row[px] = f32_to_u8(col[0]);
                out_row[px + 1] = f32_to_u8(col[1]);
                out_row[px + 2] = f32_to_u8(col[2]);
                out_row[px + 3] = f32_to_u8(col[3]);
            }
        });

    out
}

// ============================================================================
// Liquify Displacement Renderer
// ============================================================================

/// Warps `src_rgba8` using a non-destructive [`LiquifyMesh`] via parallel bilinear resampling.
///
/// Returns a fast copy when `mesh.is_identity()` is `true`.
pub fn apply_liquify_mesh(
    src_rgba8: &[u8],
    width: u32,
    height: u32,
    mesh: &LiquifyMesh,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || src_rgba8.len() != w * h * 4 || mesh.is_identity() {
        return src_rgba8.to_vec();
    }

    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let v = (y as f32 + 0.5) / height as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / width as f32;
                let [dx, dy] = mesh.sample_displacement(u, v);
                let su = (u - dx).clamp(0.0, 1.0);
                let sv = (v - dy).clamp(0.0, 1.0);
                let px_val = sample_bilinear_rgba8(src_rgba8, width, height, su, sv);
                let px = x * 4;
                out_row[px] = f32_to_u8(px_val[0]);
                out_row[px + 1] = f32_to_u8(px_val[1]);
                out_row[px + 2] = f32_to_u8(px_val[2]);
                out_row[px + 3] = f32_to_u8(px_val[3]);
            }
        });
    out
}

// ============================================================================
// Pixel Retouch Engine
// ============================================================================

#[inline]
fn point_segment_dist_uv(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    let t = if len_sq > 1e-12 {
        (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cx = a[0] + t * abx;
    let cy = a[1] + t * aby;
    ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt()
}

fn polyline_distance_uv(p: [f32; 2], pts: &[[f32; 2]]) -> f32 {
    if pts.is_empty() {
        return f32::INFINITY;
    }
    if pts.len() == 1 {
        return ((p[0] - pts[0][0]).powi(2) + (p[1] - pts[0][1]).powi(2)).sqrt();
    }
    let mut best = f32::INFINITY;
    for seg in pts.windows(2) {
        best = best.min(point_segment_dist_uv(p, seg[0], seg[1]));
    }
    best
}

#[inline]
fn brush_falloff(dist: f32, radius: f32, hardness: f32) -> f32 {
    if dist >= radius || radius <= 1e-6 {
        return 0.0;
    }
    let t = (dist / radius).clamp(0.0, 1.0);
    let inner = hardness.clamp(0.0, 0.995);
    if t <= inner {
        1.0
    } else {
        let u = (t - inner) / (1.0 - inner);
        0.5 * (1.0 + (PI * u).cos())
    }
}

#[inline]
fn tone_range_weight(luma: f32, range: ToneRange) -> f32 {
    let l = luma.clamp(0.0, 1.0);
    match range {
        ToneRange::Shadows => (1.0 - l).powi(2),
        ToneRange::Midtones => (4.0 * l * (1.0 - l)).clamp(0.0, 1.0),
        ToneRange::Highlights => l.powi(2),
    }
}

fn stroke_pixel_bbox(
    pts: &[[f32; 2]],
    radius_uv: f32,
    width: u32,
    height: u32,
) -> Option<(usize, usize, usize, usize)> {
    if pts.is_empty() || radius_uv <= 1e-6 || width == 0 || height == 0 {
        return None;
    }
    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &[u, v] in pts {
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let x0 = (((min_u - radius_uv).clamp(0.0, 1.0)) * width as f32).floor() as usize;
    let x1 = ((((max_u + radius_uv).clamp(0.0, 1.0)) * width as f32).ceil() as usize)
        .min(width as usize);
    let y0 = (((min_v - radius_uv).clamp(0.0, 1.0)) * height as f32).floor() as usize;
    let y1 = ((((max_v + radius_uv).clamp(0.0, 1.0)) * height as f32).ceil() as usize)
        .min(height as usize);
    if x0 >= x1 || y0 >= y1 {
        None
    } else {
        Some((x0, x1, y0, y1))
    }
}

fn sample_local_mean_rgb(
    src: &[u8],
    width: u32,
    height: u32,
    u: f32,
    v: f32,
    rad_px: i32,
) -> [f32; 3] {
    let wi = width as i32;
    let hi = height as i32;
    let cx = ((u.clamp(0.0, 1.0) * width as f32).floor() as i32).clamp(0, wi - 1);
    let cy = ((v.clamp(0.0, 1.0) * height as f32).floor() as i32).clamp(0, hi - 1);
    let step = (rad_px / 3).max(1);
    let mut sum = [0.0f32; 3];
    let mut cnt = 0.0f32;
    let mut dy = -rad_px;
    while dy <= rad_px {
        let ny = (cy + dy).clamp(0, hi - 1) as usize;
        let mut dx = -rad_px;
        while dx <= rad_px {
            let nx = (cx + dx).clamp(0, wi - 1) as usize;
            let idx = (ny * width as usize + nx) * 4;
            sum[0] += f32::from(src[idx]) / 255.0;
            sum[1] += f32::from(src[idx + 1]) / 255.0;
            sum[2] += f32::from(src[idx + 2]) / 255.0;
            cnt += 1.0;
            dx += step;
        }
        dy += step;
    }
    let inv = 1.0 / cnt.max(1.0);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

#[inline]
fn sample_selection_weight(selection: Option<&SelectionState>, u: f32, v: f32) -> f32 {
    let Some(sel) = selection else {
        return 1.0;
    };
    if sel.width == 0
        || sel.height == 0
        || sel.alpha_r8.len() != (sel.width as usize).saturating_mul(sel.height as usize)
    {
        return 1.0;
    }
    sample_bilinear_r8(&sel.alpha_r8, sel.width, sel.height, u, v)
}

struct SubRectSnapshot {
    x0: usize,
    y0: usize,
    sub_w: usize,
    sub_h: usize,
    full_w: u32,
    full_h: u32,
    data: Vec<u8>,
}

impl SubRectSnapshot {
    fn capture(
        full_rgba8: &[u8],
        full_w: u32,
        full_h: u32,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
    ) -> Self {
        let fw = full_w as usize;
        let fh = full_h as usize;
        let cx0 = x0.min(fw.saturating_sub(1));
        let cx1 = x1.min(fw).max((cx0 + 1).min(fw));
        let cy0 = y0.min(fh.saturating_sub(1));
        let cy1 = y1.min(fh).max((cy0 + 1).min(fh));
        let sub_w = cx1 - cx0;
        let sub_h = cy1 - cy0;
        let mut data = vec![0u8; sub_w * sub_h * 4];
        let row_bytes = sub_w * 4;
        for row in 0..sub_h {
            let src_start = ((cy0 + row) * fw + cx0) * 4;
            let dst_start = row * row_bytes;
            data[dst_start..dst_start + row_bytes]
                .copy_from_slice(&full_rgba8[src_start..src_start + row_bytes]);
        }
        Self {
            x0: cx0,
            y0: cy0,
            sub_w,
            sub_h,
            full_w,
            full_h,
            data,
        }
    }

    #[inline]
    fn pixel_at(&self, full_x: usize, full_y: usize) -> [u8; 4] {
        let lx = full_x.saturating_sub(self.x0).min(self.sub_w - 1);
        let ly = full_y.saturating_sub(self.y0).min(self.sub_h - 1);
        let p = (ly * self.sub_w + lx) * 4;
        [
            self.data[p],
            self.data[p + 1],
            self.data[p + 2],
            self.data[p + 3],
        ]
    }

    #[inline]
    fn sample_bilinear_uv(&self, u: f32, v: f32) -> [f32; 4] {
        let wi = self.full_w as i32;
        let hi = self.full_h as i32;
        let fx = u * self.full_w as f32 - 0.5;
        let fy = v * self.full_h as f32 - 0.5;
        let ix0 = fx.floor() as i32;
        let iy0 = fy.floor() as i32;
        let tx = fx - ix0 as f32;
        let ty = fy - iy0 as f32;

        let cx0 = ix0.clamp(0, wi - 1) as usize;
        let cx1 = (ix0 + 1).clamp(0, wi - 1) as usize;
        let cy0 = iy0.clamp(0, hi - 1) as usize;
        let cy1 = (iy0 + 1).clamp(0, hi - 1) as usize;

        let p00 = self.pixel_at(cx0, cy0);
        let p10 = self.pixel_at(cx1, cy0);
        let p01 = self.pixel_at(cx0, cy1);
        let p11 = self.pixel_at(cx1, cy1);

        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let top = f32::from(p00[c]) * (1.0 - tx) + f32::from(p10[c]) * tx;
            let bot = f32::from(p01[c]) * (1.0 - tx) + f32::from(p11[c]) * tx;
            out[c] = (top * (1.0 - ty) + bot * ty) / 255.0;
        }
        out
    }

    fn sample_local_mean_rgb(&self, u: f32, v: f32, rad_px: i32) -> [f32; 3] {
        let wi = self.full_w as i32;
        let hi = self.full_h as i32;
        let cx = ((u.clamp(0.0, 1.0) * self.full_w as f32).floor() as i32).clamp(0, wi - 1);
        let cy = ((v.clamp(0.0, 1.0) * self.full_h as f32).floor() as i32).clamp(0, hi - 1);
        let step = (rad_px / 3).max(1);
        let mut sum = [0.0f32; 3];
        let mut cnt = 0.0f32;
        let mut dy = -rad_px;
        while dy <= rad_px {
            let ny = (cy + dy).clamp(0, hi - 1) as usize;
            let mut dx = -rad_px;
            while dx <= rad_px {
                let nx = (cx + dx).clamp(0, wi - 1) as usize;
                let px = self.pixel_at(nx, ny);
                sum[0] += f32::from(px[0]) / 255.0;
                sum[1] += f32::from(px[1]) / 255.0;
                sum[2] += f32::from(px[2]) / 255.0;
                cnt += 1.0;
                dx += step;
            }
            dy += step;
        }
        let inv = 1.0 / cnt.max(1.0);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    }
}

/// Computes the padded pixel bounding box `[sx0..sx1, sy0..sy1)` covered by shifting
/// destination pixels `[x0..x1, y0..y1)` by `shift_uv = [du, dv]`.
#[allow(clippy::too_many_arguments)]
fn shifted_source_bbox(
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    shift_uv: [f32; 2],
    pad_px: usize,
    width: u32,
    height: u32,
) -> (usize, usize, usize, usize) {
    let w = width as usize;
    let h = height as usize;
    let u_min = (x0 as f32 + 0.5) / width as f32;
    let u_max = ((x1.saturating_sub(1)) as f32 + 0.5) / width as f32;
    let v_min = (y0 as f32 + 0.5) / height as f32;
    let v_max = ((y1.saturating_sub(1)) as f32 + 0.5) / height as f32;

    let su_min = (u_min + shift_uv[0]).clamp(0.0, 1.0);
    let su_max = (u_max + shift_uv[0]).clamp(0.0, 1.0);
    let sv_min = (v_min + shift_uv[1]).clamp(0.0, 1.0);
    let sv_max = (v_max + shift_uv[1]).clamp(0.0, 1.0);

    let pad = pad_px as isize;
    let sx0 = ((su_min * width as f32).floor() as isize - pad).clamp(0, w as isize - 1) as usize;
    let sx1 = ((su_max * width as f32).ceil() as isize + pad).clamp(sx0 as isize + 1, w as isize)
        as usize;
    let sy0 = ((sv_min * height as f32).floor() as isize - pad).clamp(0, h as isize - 1) as usize;
    let sy1 = ((sv_max * height as f32).ceil() as isize + pad).clamp(sy0 as isize + 1, h as isize)
        as usize;
    (sx0, sx1, sy0, sy1)
}

fn mask_nonzero_bbox(
    alpha_r8: &[u8],
    width: usize,
    height: usize,
    min_val: u8,
) -> Option<(usize, usize, usize, usize)> {
    let mut x0 = width;
    let mut x1 = 0usize;
    let mut y0 = height;
    let mut y1 = 0usize;
    for y in 0..height {
        let row = &alpha_r8[y * width..(y + 1) * width];
        for (x, &a) in row.iter().enumerate() {
            if a >= min_val {
                x0 = x0.min(x);
                x1 = x1.max(x + 1);
                y0 = y0.min(y);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x0 < x1 && y0 < y1 {
        Some((x0, x1, y0, y1))
    } else {
        None
    }
}

fn stroke_effective_selection<'a>(
    stroke: &RetouchStroke,
    explicit_selection: Option<&'a SelectionState>,
) -> Option<Cow<'a, SelectionState>> {
    let Some(mask) = stroke.selection_mask.as_ref() else {
        return explicit_selection.map(Cow::Borrowed);
    };
    let Some((arc_buf, mw, mh, inv)) = prepare_layer_mask(Some(mask)) else {
        return explicit_selection.map(Cow::Borrowed);
    };
    let mut buf = (*arc_buf).clone();
    if inv {
        for b in &mut buf {
            *b = 255 - *b;
        }
    }
    let mut stroke_sel = SelectionState {
        width: mw,
        height: mh,
        alpha_r8: buf,
    };
    if let Some(ext) = explicit_selection {
        if ext.width >= mw && ext.height >= mh {
            let mut merged = ext.clone();
            merged.combine(&stroke_sel, SelectionOp::Intersect);
            return Some(Cow::Owned(merged));
        }
        stroke_sel.combine(ext, SelectionOp::Intersect);
    }
    Some(Cow::Owned(stroke_sel))
}

/// Applies all non-destructive pixel [`RetouchStroke`]s sequentially to `rgba8`.
pub fn apply_retouch_strokes(rgba8: &mut [u8], width: u32, height: u32, strokes: &[RetouchStroke]) {
    apply_retouch_strokes_ex(rgba8, width, height, strokes, None, None);
}

/// Applies non-destructive pixel [`RetouchStroke`]s sequentially to `rgba8` with optional
/// `sample_source_rgba` (for `sample_all_layers` Clone/Heal) and optional [`SelectionState`]
/// clipping mask (intersected per-stroke with `stroke.selection_mask` when present).
pub fn apply_retouch_strokes_ex(
    rgba8: &mut [u8],
    width: u32,
    height: u32,
    strokes: &[RetouchStroke],
    sample_source_rgba: Option<&[u8]>,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba8.len() != w * h * 4 || strokes.is_empty() {
        return;
    }

    for stroke in strokes {
        let eff_sel_cow = stroke_effective_selection(stroke, selection);
        let eff_selection = eff_sel_cow.as_deref();
        match &stroke.kind {
            RetouchStrokeKind::Dodge { range, exposure } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let exp = exposure.clamp(0.0, 2.0);
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let idx = (y * w + x) * 4;
                        let r = f32::from(rgba8[idx]) / 255.0;
                        let g = f32::from(rgba8[idx + 1]) / 255.0;
                        let b = f32::from(rgba8[idx + 2]) / 255.0;
                        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        let k = (exp * wt * tone_range_weight(luma, *range) * 0.65).clamp(0.0, 1.0);
                        rgba8[idx] = f32_to_u8(r + (1.0 - r) * k);
                        rgba8[idx + 1] = f32_to_u8(g + (1.0 - g) * k);
                        rgba8[idx + 2] = f32_to_u8(b + (1.0 - b) * k);
                    }
                }
            }
            RetouchStrokeKind::Burn { range, exposure } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let exp = exposure.clamp(0.0, 2.0);
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let idx = (y * w + x) * 4;
                        let r = f32::from(rgba8[idx]) / 255.0;
                        let g = f32::from(rgba8[idx + 1]) / 255.0;
                        let b = f32::from(rgba8[idx + 2]) / 255.0;
                        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        let k = (exp * wt * tone_range_weight(luma, *range) * 0.65).clamp(0.0, 1.0);
                        rgba8[idx] = f32_to_u8(r * (1.0 - k));
                        rgba8[idx + 1] = f32_to_u8(g * (1.0 - k));
                        rgba8[idx + 2] = f32_to_u8(b * (1.0 - k));
                    }
                }
            }
            RetouchStrokeKind::Sponge { saturate, flow } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let fl = flow.clamp(0.0, 2.0);
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let idx = (y * w + x) * 4;
                        let r = f32::from(rgba8[idx]) / 255.0;
                        let g = f32::from(rgba8[idx + 1]) / 255.0;
                        let b = f32::from(rgba8[idx + 2]) / 255.0;
                        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        let k = (fl * wt * 0.85).clamp(0.0, 1.0);
                        let factor = if *saturate { 1.0 + k } else { 1.0 - k };
                        rgba8[idx] = f32_to_u8(luma + (r - luma) * factor);
                        rgba8[idx + 1] = f32_to_u8(luma + (g - luma) * factor);
                        rgba8[idx + 2] = f32_to_u8(luma + (b - luma) * factor);
                    }
                }
            }
            RetouchStrokeKind::CloneStamp { source_uv, opacity } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let op = opacity.clamp(0.0, 1.0);
                let anchor = stroke.points_uv[0];
                let ext_source: Option<&[u8]> = if stroke.sample_all_layers {
                    sample_source_rgba.filter(|ext| ext.len() == rgba8.len())
                } else {
                    None
                };
                let local_snap: Option<SubRectSnapshot> = if ext_source.is_none() {
                    let shift = [source_uv[0] - anchor[0], source_uv[1] - anchor[1]];
                    let (sx0, sx1, sy0, sy1) =
                        shifted_source_bbox(x0, x1, y0, y1, shift, 2, width, height);
                    Some(SubRectSnapshot::capture(
                        rgba8, width, height, sx0, sx1, sy0, sy1,
                    ))
                } else {
                    None
                };
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * op
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let su = (source_uv[0] + (u - anchor[0])).clamp(0.0, 1.0);
                        let sv = (source_uv[1] + (v - anchor[1])).clamp(0.0, 1.0);
                        let s = if let Some(ext) = ext_source {
                            sample_bilinear_rgba8(ext, width, height, su, sv)
                        } else {
                            local_snap
                                .as_ref()
                                .expect("local snapshot captured")
                                .sample_bilinear_uv(su, sv)
                        };
                        let idx = (y * w + x) * 4;
                        let a_s = (s[3] * wt).clamp(0.0, 1.0);
                        let a_d = f32::from(rgba8[idx + 3]) / 255.0;
                        let out_a = a_s + a_d * (1.0 - a_s);
                        if out_a > 1e-6 {
                            for c in 0..3 {
                                let d = f32::from(rgba8[idx + c]) / 255.0;
                                let out_c = (s[c] * a_s + d * a_d * (1.0 - a_s)) / out_a;
                                rgba8[idx + c] = f32_to_u8(out_c);
                            }
                            rgba8[idx + 3] = f32_to_u8(out_a);
                        }
                    }
                }
            }
            RetouchStrokeKind::HealBrush { source_uv, opacity } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let op = opacity.clamp(0.0, 1.0);
                let anchor = stroke.points_uv[0];
                let rad_px = ((stroke.radius_uv * width.min(height) as f32) * 0.45)
                    .round()
                    .clamp(2.0, 18.0) as i32;
                let ext_source: Option<&[u8]> = if stroke.sample_all_layers {
                    sample_source_rgba.filter(|ext| ext.len() == rgba8.len())
                } else {
                    None
                };
                let local_snaps: Option<(SubRectSnapshot, SubRectSnapshot)> =
                    if ext_source.is_none() {
                        let pad = rad_px as usize + 2;
                        let shift = [source_uv[0] - anchor[0], source_uv[1] - anchor[1]];
                        let (sx0, sx1, sy0, sy1) =
                            shifted_source_bbox(x0, x1, y0, y1, shift, pad, width, height);
                        let dx0 = x0.saturating_sub(pad);
                        let dx1 = (x1 + pad).min(w);
                        let dy0 = y0.saturating_sub(pad);
                        let dy1 = (y1 + pad).min(h);
                        Some((
                            SubRectSnapshot::capture(rgba8, width, height, sx0, sx1, sy0, sy1),
                            SubRectSnapshot::capture(rgba8, width, height, dx0, dx1, dy0, dy1),
                        ))
                    } else {
                        None
                    };
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * op
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let su = (source_uv[0] + (u - anchor[0])).clamp(0.0, 1.0);
                        let sv = (source_uv[1] + (v - anchor[1])).clamp(0.0, 1.0);
                        let (src_px, src_low, dst_low) = if let Some(ext) = ext_source {
                            (
                                sample_bilinear_rgba8(ext, width, height, su, sv),
                                sample_local_mean_rgb(ext, width, height, su, sv, rad_px),
                                sample_local_mean_rgb(ext, width, height, u, v, rad_px),
                            )
                        } else {
                            let (src_snap, dst_snap) =
                                local_snaps.as_ref().expect("local heal snapshots captured");
                            (
                                src_snap.sample_bilinear_uv(su, sv),
                                src_snap.sample_local_mean_rgb(su, sv, rad_px),
                                dst_snap.sample_local_mean_rgb(u, v, rad_px),
                            )
                        };
                        let idx = (y * w + x) * 4;
                        let healed = [
                            (dst_low[0] + (src_px[0] - src_low[0])).clamp(0.0, 1.0),
                            (dst_low[1] + (src_px[1] - src_low[1])).clamp(0.0, 1.0),
                            (dst_low[2] + (src_px[2] - src_low[2])).clamp(0.0, 1.0),
                        ];
                        let a_s = (src_px[3] * wt).clamp(0.0, 1.0);
                        let a_d = f32::from(rgba8[idx + 3]) / 255.0;
                        let out_a = a_s + a_d * (1.0 - a_s);
                        if out_a > 1e-6 {
                            for c in 0..3 {
                                let d = f32::from(rgba8[idx + c]) / 255.0;
                                let out_c = (healed[c] * a_s + d * a_d * (1.0 - a_s)) / out_a;
                                rgba8[idx + c] = f32_to_u8(out_c);
                            }
                            rgba8[idx + 3] = f32_to_u8(out_a);
                        }
                    }
                }
            }
            RetouchStrokeKind::Paint {
                color_rgba,
                opacity,
            } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let paint_a = color_rgba[3].clamp(0.0, 1.0) * opacity.clamp(0.0, 1.0);
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let a_s = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * paint_a
                            * sample_selection_weight(eff_selection, u, v);
                        if a_s <= 1e-5 {
                            continue;
                        }
                        let idx = (y * w + x) * 4;
                        let a_d = f32::from(rgba8[idx + 3]) / 255.0;
                        let out_a = a_s + a_d * (1.0 - a_s);
                        if out_a > 1e-6 {
                            for c in 0..3 {
                                let d = f32::from(rgba8[idx + c]) / 255.0;
                                let s = color_rgba[c].clamp(0.0, 1.0);
                                let out_c = (s * a_s + d * a_d * (1.0 - a_s)) / out_a;
                                rgba8[idx + c] = f32_to_u8(out_c);
                            }
                            rgba8[idx + 3] = f32_to_u8(out_a);
                        }
                    }
                }
            }
            RetouchStrokeKind::Erase { opacity } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let op = opacity.clamp(0.0, 1.0);
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * op
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let idx = (y * w + x) * 4;
                        let a = f32::from(rgba8[idx + 3]) / 255.0;
                        rgba8[idx + 3] = f32_to_u8(a * (1.0 - wt));
                    }
                }
            }
            RetouchStrokeKind::BlurBrush { strength } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let str_clamped = strength.clamp(0.0, 1.0);
                if str_clamped <= 1e-5 {
                    continue;
                }
                let snap = SubRectSnapshot::capture(
                    rgba8,
                    width,
                    height,
                    x0.saturating_sub(2),
                    (x1 + 2).min(w),
                    y0.saturating_sub(2),
                    (y1 + 2).min(h),
                );
                let wi = w as i32;
                let hi = h as i32;
                const K5: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    let yi = y as i32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * str_clamped
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let xi = x as i32;
                        let mut acc = [0.0f32; 3];
                        for dy in -2..=2 {
                            let ny = (yi + dy).clamp(0, hi - 1) as usize;
                            let wy = K5[(dy + 2) as usize];
                            for dx in -2..=2 {
                                let nx = (xi + dx).clamp(0, wi - 1) as usize;
                                let kw = wy * K5[(dx + 2) as usize] * (1.0 / 256.0);
                                let px = snap.pixel_at(nx, ny);
                                acc[0] += f32::from(px[0]) / 255.0 * kw;
                                acc[1] += f32::from(px[1]) / 255.0 * kw;
                                acc[2] += f32::from(px[2]) / 255.0 * kw;
                            }
                        }
                        let orig_px = snap.pixel_at(x, y);
                        let idx = (y * w + x) * 4;
                        for c in 0..3 {
                            let orig = f32::from(orig_px[c]) / 255.0;
                            rgba8[idx + c] = f32_to_u8(orig * (1.0 - wt) + acc[c] * wt);
                        }
                    }
                }
            }
            RetouchStrokeKind::SharpenBrush { strength } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let str_clamped = strength.clamp(0.0, 2.0);
                if str_clamped <= 1e-5 {
                    continue;
                }
                let snap = SubRectSnapshot::capture(
                    rgba8,
                    width,
                    height,
                    x0.saturating_sub(1),
                    (x1 + 1).min(w),
                    y0.saturating_sub(1),
                    (y1 + 1).min(h),
                );
                let wi = w as i32;
                let hi = h as i32;
                const K3: [f32; 3] = [1.0, 2.0, 1.0];
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    let yi = y as i32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let xi = x as i32;
                        let mut blur = [0.0f32; 3];
                        for dy in -1..=1 {
                            let ny = (yi + dy).clamp(0, hi - 1) as usize;
                            let wy = K3[(dy + 1) as usize];
                            for dx in -1..=1 {
                                let nx = (xi + dx).clamp(0, wi - 1) as usize;
                                let kw = wy * K3[(dx + 1) as usize] * (1.0 / 16.0);
                                let px = snap.pixel_at(nx, ny);
                                blur[0] += f32::from(px[0]) / 255.0 * kw;
                                blur[1] += f32::from(px[1]) / 255.0 * kw;
                                blur[2] += f32::from(px[2]) / 255.0 * kw;
                            }
                        }
                        let orig_px = snap.pixel_at(x, y);
                        let idx = (y * w + x) * 4;
                        let gain = 1.5 * str_clamped * wt;
                        for c in 0..3 {
                            let orig = f32::from(orig_px[c]) / 255.0;
                            let sharp = (orig + (orig - blur[c]) * gain).clamp(0.0, 1.0);
                            rgba8[idx + c] = f32_to_u8(sharp);
                        }
                    }
                }
            }
            RetouchStrokeKind::SmudgeBrush { strength } => {
                if stroke.points_uv.len() < 2 || stroke.radius_uv <= 1e-6 {
                    continue;
                }
                let str_clamped = strength.clamp(0.0, 1.0);
                if str_clamped <= 1e-5 {
                    continue;
                }
                let wf = width as f32;
                let hf = height as f32;
                let rad_px = (stroke.radius_uv * width.min(height) as f32)
                    .round()
                    .clamp(1.0, 96.0) as i32;
                let diam = (rad_px * 2 + 1) as usize;
                let step_px = (rad_px as f32 * 0.25).clamp(1.0, 4.0);
                let carry = (0.35 + 0.58 * str_clamped).clamp(0.0, 0.95);
                let wi = w as i32;
                let hi = h as i32;

                // Seed the circular smudge pickup buffer at the stroke's initial point.
                let mut pickup = vec![[0.0f32; 4]; diam * diam];
                let p0x = (stroke.points_uv[0][0] * wf).round() as i32;
                let p0y = (stroke.points_uv[0][1] * hf).round() as i32;
                for oy in -rad_px..=rad_px {
                    let sy = (p0y + oy).clamp(0, hi - 1) as usize;
                    for ox in -rad_px..=rad_px {
                        let sx = (p0x + ox).clamp(0, wi - 1) as usize;
                        let src_i = (sy * w + sx) * 4;
                        let bi = (oy + rad_px) as usize * diam + (ox + rad_px) as usize;
                        pickup[bi] = [
                            f32::from(rgba8[src_i]) / 255.0,
                            f32::from(rgba8[src_i + 1]) / 255.0,
                            f32::from(rgba8[src_i + 2]) / 255.0,
                            f32::from(rgba8[src_i + 3]) / 255.0,
                        ];
                    }
                }

                // Walk along each segment carrying & blending the pickup buffer forward.
                for seg in stroke.points_uv.windows(2) {
                    let ax = seg[0][0] * wf;
                    let ay = seg[0][1] * hf;
                    let bx = seg[1][0] * wf;
                    let by = seg[1][1] * hf;
                    let seg_len = ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt();
                    let steps = (seg_len / step_px).ceil().max(1.0) as usize;
                    for s in 1..=steps {
                        let t = s as f32 / steps as f32;
                        let cx = (ax + (bx - ax) * t).round() as i32;
                        let cy = (ay + (by - ay) * t).round() as i32;
                        for oy in -rad_px..=rad_px {
                            let py = cy + oy;
                            if py < 0 || py >= hi {
                                continue;
                            }
                            let v = (py as f32 + 0.5) / hf;
                            for ox in -rad_px..=rad_px {
                                let px = cx + ox;
                                if px < 0 || px >= wi {
                                    continue;
                                }
                                let dist_px = ((ox * ox + oy * oy) as f32).sqrt();
                                if dist_px >= rad_px as f32 {
                                    continue;
                                }
                                let u = (px as f32 + 0.5) / wf;
                                let wt = brush_falloff(
                                    dist_px / width.min(height) as f32,
                                    stroke.radius_uv,
                                    stroke.hardness,
                                ) * str_clamped
                                    * sample_selection_weight(eff_selection, u, v);
                                if wt <= 1e-5 {
                                    continue;
                                }
                                let idx = (py as usize * w + px as usize) * 4;
                                let bi = (oy + rad_px) as usize * diam + (ox + rad_px) as usize;
                                let dst_orig = [
                                    f32::from(rgba8[idx]) / 255.0,
                                    f32::from(rgba8[idx + 1]) / 255.0,
                                    f32::from(rgba8[idx + 2]) / 255.0,
                                    f32::from(rgba8[idx + 3]) / 255.0,
                                ];
                                let carried = pickup[bi];
                                for c in 0..3 {
                                    let blended = dst_orig[c] * (1.0 - wt) + carried[c] * wt;
                                    rgba8[idx + c] = f32_to_u8(blended);
                                    pickup[bi][c] =
                                        carried[c] * carry + dst_orig[c] * (1.0 - carry);
                                }
                            }
                        }
                    }
                }
            }
            RetouchStrokeKind::PatchTransfer {
                lasso_uv,
                target_offset_uv,
                move_mode,
            } => {
                if lasso_uv.len() < 3 {
                    continue;
                }
                let raw_sel = SelectionState::from_lasso(width, height, lasso_uv);
                if raw_sel.is_empty() {
                    continue;
                }
                let mut feathered = raw_sel.clone();
                let feather_r = (width.min(height) as f32 * 0.012).clamp(1.5, 10.0);
                feathered.feather(feather_r);
                if let Some(sel) = eff_selection {
                    feathered.combine(sel, SelectionOp::Intersect);
                }

                let Some((lx0, lx1, ly0, ly1)) = mask_nonzero_bbox(&feathered.alpha_r8, w, h, 1)
                else {
                    continue;
                };

                if !*move_mode {
                    // Patch mode: sample source shifted by +target_offset_uv with luminance matching.
                    let dst_snap =
                        SubRectSnapshot::capture(rgba8, width, height, lx0, lx1, ly0, ly1);
                    let (sx0, sx1, sy0, sy1) = shifted_source_bbox(
                        lx0,
                        lx1,
                        ly0,
                        ly1,
                        *target_offset_uv,
                        2,
                        width,
                        height,
                    );
                    let src_snap =
                        SubRectSnapshot::capture(rgba8, width, height, sx0, sx1, sy0, sy1);

                    let mut dst_sum = [0.0f64; 3];
                    let mut src_sum = [0.0f64; 3];
                    let mut w_sum = 0.0f64;

                    for y in ly0..ly1 {
                        let v = (y as f32 + 0.5) / height as f32;
                        for x in lx0..lx1 {
                            let m = f32::from(feathered.alpha_r8[y * w + x]) / 255.0;
                            if m <= 1e-4 {
                                continue;
                            }
                            let u = (x as f32 + 0.5) / width as f32;
                            let su = (u + target_offset_uv[0]).clamp(0.0, 1.0);
                            let sv = (v + target_offset_uv[1]).clamp(0.0, 1.0);
                            let s = src_snap.sample_bilinear_uv(su, sv);
                            let d_px = dst_snap.pixel_at(x, y);
                            let mw = f64::from(m);
                            for c in 0..3 {
                                dst_sum[c] += f64::from(d_px[c]) / 255.0 * mw;
                                src_sum[c] += f64::from(s[c]) * mw;
                            }
                            w_sum += mw;
                        }
                    }

                    let inv = 1.0 / w_sum.max(1e-6);
                    let delta = [
                        ((dst_sum[0] - src_sum[0]) * inv) as f32 * 0.65,
                        ((dst_sum[1] - src_sum[1]) * inv) as f32 * 0.65,
                        ((dst_sum[2] - src_sum[2]) * inv) as f32 * 0.65,
                    ];

                    for y in ly0..ly1 {
                        let v = (y as f32 + 0.5) / height as f32;
                        for x in lx0..lx1 {
                            let m = f32::from(feathered.alpha_r8[y * w + x]) / 255.0;
                            if m <= 1e-4 {
                                continue;
                            }
                            let u = (x as f32 + 0.5) / width as f32;
                            let su = (u + target_offset_uv[0]).clamp(0.0, 1.0);
                            let sv = (v + target_offset_uv[1]).clamp(0.0, 1.0);
                            let s = src_snap.sample_bilinear_uv(su, sv);
                            let idx = (y * w + x) * 4;
                            for c in 0..3 {
                                let d = f32::from(rgba8[idx + c]) / 255.0;
                                let patched = (s[c] + delta[c]).clamp(0.0, 1.0);
                                rgba8[idx + c] = f32_to_u8(d * (1.0 - m) + patched * m);
                            }
                        }
                    }
                } else {
                    // Content-Aware Move mode:
                    // Snapshot only the union of `feathered` and `raw_sel` bounding boxes padded by 2px
                    // so every 8-direction boundary ray hit and moved pixel lies inside `snap`.
                    let (ux0, ux1, uy0, uy1) = if let Some((rx0, rx1, ry0, ry1)) =
                        mask_nonzero_bbox(&raw_sel.alpha_r8, w, h, 16)
                    {
                        (lx0.min(rx0), lx1.max(rx1), ly0.min(ry0), ly1.max(ry1))
                    } else {
                        (lx0, lx1, ly0, ly1)
                    };
                    let snap = SubRectSnapshot::capture(
                        rgba8,
                        width,
                        height,
                        ux0.saturating_sub(2),
                        (ux1 + 2).min(w),
                        uy0.saturating_sub(2),
                        (uy1 + 2).min(h),
                    );

                    // Step 1: Fill vacated origin (raw_sel) with 8-direction boundary interpolation.
                    let dirs: [(i32, i32); 8] = [
                        (-1, 0),
                        (1, 0),
                        (0, -1),
                        (0, 1),
                        (-1, -1),
                        (1, -1),
                        (-1, 1),
                        (1, 1),
                    ];
                    let wi = w as i32;
                    let hi = h as i32;
                    let max_steps = wi.max(hi);
                    for y in ly0..ly1 {
                        for x in lx0..lx1 {
                            let m = f32::from(feathered.alpha_r8[y * w + x]) / 255.0;
                            if m <= 1e-4 {
                                continue;
                            }
                            let mut acc = [0.0f32; 3];
                            let mut w_tot = 0.0f32;
                            for &(dx, dy) in &dirs {
                                for step in 1..=max_steps {
                                    let nx = x as i32 + dx * step;
                                    let ny = y as i32 + dy * step;
                                    if nx < 0 || ny < 0 || nx >= wi || ny >= hi {
                                        break;
                                    }
                                    let n_idx = ny as usize * w + nx as usize;
                                    if raw_sel.alpha_r8[n_idx] < 16 {
                                        let dist =
                                            ((dx * dx + dy * dy) as f32).sqrt() * step as f32;
                                        let wt = 1.0 / (dist * dist).max(1.0);
                                        let px = snap.pixel_at(nx as usize, ny as usize);
                                        acc[0] += f32::from(px[0]) / 255.0 * wt;
                                        acc[1] += f32::from(px[1]) / 255.0 * wt;
                                        acc[2] += f32::from(px[2]) / 255.0 * wt;
                                        w_tot += wt;
                                        break;
                                    }
                                }
                            }
                            if w_tot > 1e-6 {
                                let idx = (y * w + x) * 4;
                                for c in 0..3 {
                                    let fill = (acc[c] / w_tot).clamp(0.0, 1.0);
                                    let orig = f32::from(rgba8[idx + c]) / 255.0;
                                    rgba8[idx + c] = f32_to_u8(orig * (1.0 - m) + fill * m);
                                }
                            }
                        }
                    }

                    // Step 2: Paste the moved lasso pixels at +target_offset_uv with feathered edges.
                    let off_x = (target_offset_uv[0] * width as f32).round() as i32;
                    let off_y = (target_offset_uv[1] * height as f32).round() as i32;
                    for sy in ly0..ly1 {
                        let dy = sy as i32 + off_y;
                        if dy < 0 || dy >= hi {
                            continue;
                        }
                        for sx in lx0..lx1 {
                            let dx = sx as i32 + off_x;
                            if dx < 0 || dx >= wi {
                                continue;
                            }
                            let s_idx = sy * w + sx;
                            let m = f32::from(feathered.alpha_r8[s_idx]) / 255.0;
                            if m <= 1e-4 {
                                continue;
                            }
                            let dst_idx = (dy as usize * w + dx as usize) * 4;
                            let src_px = snap.pixel_at(sx, sy);
                            for c in 0..3 {
                                let d = f32::from(rgba8[dst_idx + c]) / 255.0;
                                let s = f32::from(src_px[c]) / 255.0;
                                rgba8[dst_idx + c] = f32_to_u8(d * (1.0 - m) + s * m);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Paint Bucket flood fill tool: fills contiguous or global pixels matching the seed color within
/// perceptual `tolerance` (`0..=1`), optionally clipped by `selection`.
#[allow(clippy::too_many_arguments)]
pub fn flood_fill_rgba8(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    seed_uv: [f32; 2],
    fill_rgba: [u8; 4],
    tolerance: f32,
    contiguous: bool,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w.saturating_mul(h);
    if w == 0 || h == 0 || rgba.len() != pixel_count * 4 {
        return;
    }

    let sx = ((seed_uv[0].clamp(0.0, 1.0) * width as f32).floor() as usize).min(w - 1);
    let sy = ((seed_uv[1].clamp(0.0, 1.0) * height as f32).floor() as usize).min(h - 1);
    let s_idx = (sy * w + sx) * 4;
    let seed = [
        rgba[s_idx],
        rgba[s_idx + 1],
        rgba[s_idx + 2],
        rgba[s_idx + 3],
    ];

    let tol = tolerance.clamp(0.0, 1.0);
    let hard = tol * 0.85;
    let soft = if tol <= 1e-6 {
        1e-5
    } else {
        (tol * 1.15).max(hard + 1e-4)
    };

    let eval_match = |buf: &[u8], idx: usize| -> f32 {
        let p = idx * 4;
        let rgb_d = perceptual_rgb_distance(
            [seed[0], seed[1], seed[2]],
            [buf[p], buf[p + 1], buf[p + 2]],
        );
        let alpha_d = (f32::from(seed[3]) - f32::from(buf[p + 3])).abs() / 255.0;
        let dist = rgb_d.max(alpha_d);
        if dist <= hard {
            1.0
        } else if dist >= soft {
            0.0
        } else {
            let t = ((soft - dist) / (soft - hard)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
    };

    let mut match_mask = vec![0.0f32; pixel_count];
    if contiguous {
        let mut visited = vec![false; pixel_count];
        let mut queue = VecDeque::new();
        let start = sy * w + sx;
        visited[start] = true;
        match_mask[start] = 1.0;
        queue.push_back((sx, sy));

        while let Some((x, y)) = queue.pop_front() {
            let neighbors = [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ];
            for (nx, ny) in neighbors {
                if nx >= w || ny >= h {
                    continue;
                }
                let n_idx = ny * w + nx;
                if visited[n_idx] {
                    continue;
                }
                visited[n_idx] = true;
                let w_m = eval_match(rgba, n_idx);
                if w_m > 1e-4 {
                    match_mask[n_idx] = w_m;
                    queue.push_back((nx, ny));
                }
            }
        }
    } else {
        match_mask
            .par_iter_mut()
            .enumerate()
            .for_each(|(idx, out)| {
                *out = eval_match(rgba, idx);
            });
    }

    let fill_f = [
        f32::from(fill_rgba[0]) / 255.0,
        f32::from(fill_rgba[1]) / 255.0,
        f32::from(fill_rgba[2]) / 255.0,
        f32::from(fill_rgba[3]) / 255.0,
    ];
    rgba.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / height as f32;
            for x in 0..w {
                let m = match_mask[y * w + x];
                if m <= 1e-5 {
                    continue;
                }
                let u = (x as f32 + 0.5) / width as f32;
                let sel_w = sample_selection_weight(selection, u, v);
                let a_s = (fill_f[3] * m * sel_w).clamp(0.0, 1.0);
                if a_s <= 1e-5 {
                    continue;
                }
                let px = x * 4;
                if a_s >= 1.0 - 1e-5 {
                    row[px..px + 4].copy_from_slice(&fill_rgba);
                } else {
                    let dst = [
                        f32::from(row[px]) / 255.0,
                        f32::from(row[px + 1]) / 255.0,
                        f32::from(row[px + 2]) / 255.0,
                        f32::from(row[px + 3]) / 255.0,
                    ];
                    let comp = composite_over_rgba(dst, [fill_f[0], fill_f[1], fill_f[2], a_s]);
                    row[px] = f32_to_u8(comp[0]);
                    row[px + 1] = f32_to_u8(comp[1]);
                    row[px + 2] = f32_to_u8(comp[2]);
                    row[px + 3] = f32_to_u8(comp[3]);
                }
            }
        });
}

/// One-Click Frequency Separation: splits `src_rgba8` into a Low-Frequency Color layer and a
/// High-Frequency `LinearLight` 50%-gray Texture layer `(orig - low) * 0.5 + 128` that
/// mathematically reconstructs the original image when composited.
pub fn build_frequency_separation_layers(
    src_rgba8: &[u8],
    width: u32,
    height: u32,
    blur_radius_px: f32,
    use_surface_blur: bool,
) -> (ComposeLayer, ComposeLayer) {
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let mut low = if src_rgba8.len() == pixel_count * 4 {
        src_rgba8.to_vec()
    } else {
        let mut padded = vec![0u8; pixel_count * 4];
        let n = src_rgba8.len().min(padded.len());
        padded[..n].copy_from_slice(&src_rgba8[..n]);
        padded
    };
    let orig = low.clone();

    let radius = blur_radius_px.clamp(0.5, 128.0);
    let filter = if use_surface_blur {
        SmartFilter::SurfaceBlur {
            radius_px: radius,
            threshold: 0.12,
        }
    } else {
        SmartFilter::GaussianBlur { radius_px: radius }
    };
    apply_smart_filter(&mut low, width, height, &filter);

    let mut high = vec![0u8; pixel_count * 4];
    high.par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(i, dst)| {
            let p = i * 4;
            for c in 0..3 {
                let o = f32::from(orig[p + c]) / 255.0;
                let l = f32::from(low[p + c]) / 255.0;
                dst[c] = f32_to_u8((o - l) * 0.5 + 0.5);
            }
            dst[3] = orig[p + 3];
        });

    let low_layer = ComposeLayer {
        id: "freq_low".to_owned(),
        name: "Low Frequency (Color)".to_owned(),
        blend_mode: BlendMode::Normal,
        kind: ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8: Arc::new(low),
        },
        ..Default::default()
    };
    let high_layer = ComposeLayer {
        id: "freq_high".to_owned(),
        name: "High Frequency (Texture)".to_owned(),
        blend_mode: BlendMode::LinearLight,
        kind: ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8: Arc::new(high),
        },
        ..Default::default()
    };

    (low_layer, high_layer)
}

// ============================================================================
// One-Click AI Sky Replacement Renderer
// ============================================================================

/// Rendered sky layer pixels plus foreground lighting harmonization metadata.
#[derive(Debug, Clone)]
pub struct SkyLayerRenderResult {
    pub rgba8: Vec<u8>,
    /// Target sky ambient color tint (`[0..=1]` RGB) for harmonizing foreground lighting.
    pub foreground_tint_rgb: [f32; 3],
    /// Requested foreground color-match strength (`0..=1`).
    pub foreground_match_strength: f32,
}

#[inline]
fn hash2(ix: i32, iy: i32) -> f32 {
    let mut n = (ix.wrapping_mul(374_761_393)).wrapping_add(iy.wrapping_mul(668_265_263)) as u32;
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^= n >> 16;
    (n & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn value_noise2(x: f32, y: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(ix, iy);
    let b = hash2(ix + 1, iy);
    let c = hash2(ix, iy + 1);
    let d = hash2(ix + 1, iy + 1);
    (a * (1.0 - ux) + b * ux) * (1.0 - uy) + (c * (1.0 - ux) + d * ux) * uy
}

fn fbm2(mut x: f32, mut y: f32, octaves: usize) -> f32 {
    let mut val = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    for _ in 0..octaves {
        val += amp * value_noise2(x, y);
        norm += amp;
        x = x * 2.03 + 17.1;
        y = y * 2.01 + 31.7;
        amp *= 0.5;
    }
    val / norm.max(1e-6)
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let tc = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * tc,
        a[1] + (b[1] - a[1]) * tc,
        a[2] + (b[2] - a[2]) * tc,
    ]
}

#[inline]
fn apply_sky_temp_brightness(rgb: [f32; 3], temp_shift: f32, brightness: f32) -> [f32; 3] {
    let t = temp_shift.clamp(-1.0, 1.0);
    let gain = 2.0_f32.powf(brightness.clamp(-2.0, 2.0));
    let r = (rgb[0] * (1.0 + 0.24 * t) * gain).clamp(0.0, 1.0);
    let g = (rgb[1] * (1.0 + 0.04 * t) * gain).clamp(0.0, 1.0);
    let b = (rgb[2] * (1.0 - 0.24 * t) * gain).clamp(0.0, 1.0);
    [r, g, b]
}

/// Renders either a custom external sky photo or one of the 5 procedural studio skies
/// (`GoldenSunset`, `DramaticClouds`, `ClearBlue`, `TwilightStars`, `OvercastSoft`).
pub fn render_sky_replacement_layer(
    spec: &SkyReplacementSpec,
    width: u32,
    height: u32,
    image_cache: Option<&mut ImageLayerCache>,
) -> SkyLayerRenderResult {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return SkyLayerRenderResult {
            rgba8: Vec::new(),
            foreground_tint_rgb: [1.0, 1.0, 1.0],
            foreground_match_strength: 0.0,
        };
    }

    // Attempt custom sky image first if configured.
    if let Some(path) = &spec.custom_sky_path {
        let loaded = if let Some(cache) = image_cache {
            cache.get_or_load(path)
        } else {
            image::open(path).ok().map(|img| {
                let rgba = img.to_rgba8();
                let (sw, sh) = rgba.dimensions();
                Arc::new(CachedImageLayer {
                    width: sw,
                    height: sh,
                    rgba8: rgba.into_raw(),
                })
            })
        };

        if let Some(sky_img) = loaded {
            let mut out = vec![0u8; w * h * 4];
            let flip_h = spec.flip_horizontal;
            let h_shift = spec.horizon_shift_uv;
            let temp = spec.temperature_shift;
            let bright = spec.brightness;
            let sum = out
                .par_chunks_exact_mut(w * 4)
                .enumerate()
                .map(|(y, out_row)| {
                    let v = (y as f32 + 0.5) / height as f32;
                    let sv = (v - h_shift).clamp(0.0, 1.0);
                    let mut row_sum = [0.0f64; 3];
                    for x in 0..w {
                        let mut u = (x as f32 + 0.5) / width as f32;
                        if flip_h {
                            u = 1.0 - u;
                        }
                        let s = sample_bilinear_rgba8(
                            &sky_img.rgba8,
                            sky_img.width,
                            sky_img.height,
                            u,
                            sv,
                        );
                        let rgb = apply_sky_temp_brightness([s[0], s[1], s[2]], temp, bright);
                        let px = x * 4;
                        out_row[px] = f32_to_u8(rgb[0]);
                        out_row[px + 1] = f32_to_u8(rgb[1]);
                        out_row[px + 2] = f32_to_u8(rgb[2]);
                        out_row[px + 3] = 255;
                        row_sum[0] += f64::from(rgb[0]);
                        row_sum[1] += f64::from(rgb[1]);
                        row_sum[2] += f64::from(rgb[2]);
                    }
                    row_sum
                })
                .reduce(
                    || [0.0f64; 3],
                    |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
                );
            let inv = 1.0 / (w * h).max(1) as f64;
            return SkyLayerRenderResult {
                rgba8: out,
                foreground_tint_rgb: [
                    (sum[0] * inv) as f32,
                    (sum[1] * inv) as f32,
                    (sum[2] * inv) as f32,
                ],
                foreground_match_strength: spec.foreground_match.clamp(0.0, 1.0),
            };
        }
    }

    // Procedural built-in skies
    let aspect = width as f32 / height.max(1) as f32;
    let preset = spec.builtin_sky;
    let flip_h = spec.flip_horizontal;
    let h_shift = spec.horizon_shift_uv;
    let temp = spec.temperature_shift;
    let bright = spec.brightness;

    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let v = (y as f32 + 0.5) / height as f32;
            let y_sky = (v - h_shift).clamp(0.0, 1.0);
            for x in 0..w {
                let mut u = (x as f32 + 0.5) / width as f32;
                if flip_h {
                    u = 1.0 - u;
                }

                let rgb = match preset {
                    BuiltinSkyPreset::GoldenSunset => {
                        let base = if y_sky < 0.52 {
                            lerp3([0.13, 0.16, 0.34], [0.88, 0.45, 0.33], y_sky / 0.52)
                        } else {
                            lerp3([0.88, 0.45, 0.33], [1.0, 0.80, 0.45], (y_sky - 0.52) / 0.48)
                        };
                        let dx = (u - 0.66) * aspect;
                        let dy = y_sky - 0.72;
                        let sun_d = (dx * dx + dy * dy).sqrt();
                        let sun_halo = (-sun_d * 3.8).exp() * 0.55 + (-sun_d * 18.0).exp() * 0.85;
                        let cloud = fbm2(u * 4.5 + 1.2, y_sky * 7.0 + 0.3, 5);
                        let cloud_mask = ((cloud - 0.44) / 0.34).clamp(0.0, 1.0)
                            * (1.0 - (y_sky - 0.85).max(0.0) * 4.0).clamp(0.0, 1.0);
                        let cloud_col =
                            lerp3([0.38, 0.22, 0.32], [1.0, 0.74, 0.46], y_sky.powf(0.7));
                        let mixed = lerp3(base, cloud_col, cloud_mask * 0.72);
                        [
                            (mixed[0] + sun_halo * 1.0).clamp(0.0, 1.0),
                            (mixed[1] + sun_halo * 0.76).clamp(0.0, 1.0),
                            (mixed[2] + sun_halo * 0.38).clamp(0.0, 1.0),
                        ]
                    }
                    BuiltinSkyPreset::DramaticClouds => {
                        let base = lerp3([0.14, 0.21, 0.34], [0.56, 0.62, 0.70], y_sky.powf(0.85));
                        let c1 = fbm2(u * 3.6 + 5.1, y_sky * 5.2 + 1.4, 5);
                        let c2 = fbm2(u * 7.8 + 2.3, y_sky * 10.5 + 4.7, 4);
                        let billow = ((c1 * 0.7 + c2 * 0.3 - 0.36) / 0.42).clamp(0.0, 1.0);
                        let rim = ((c2 - 0.55) * 3.2).clamp(0.0, 1.0) * billow;
                        let storm_col = lerp3([0.20, 0.23, 0.30], [0.85, 0.87, 0.90], rim);
                        lerp3(base, storm_col, billow * 0.86)
                    }
                    BuiltinSkyPreset::ClearBlue => {
                        let base = lerp3([0.10, 0.36, 0.78], [0.68, 0.86, 0.98], y_sky.powf(0.9));
                        let cirrus = fbm2(u * 2.5 + 9.0, y_sky * 12.0 + 3.0, 4);
                        let wisp = ((cirrus - 0.58) / 0.30).clamp(0.0, 1.0) * 0.28;
                        lerp3(base, [0.96, 0.98, 1.0], wisp)
                    }
                    BuiltinSkyPreset::TwilightStars => {
                        let base = if y_sky < 0.65 {
                            lerp3([0.02, 0.03, 0.10], [0.10, 0.12, 0.28], y_sky / 0.65)
                        } else {
                            lerp3(
                                [0.10, 0.12, 0.28],
                                [0.36, 0.20, 0.38],
                                (y_sky - 0.65) / 0.35,
                            )
                        };
                        // Subtle milky way band
                        let diag = (u * 0.8 + y_sky * 0.6 - 0.72).abs();
                        let band = (-diag * 6.5).exp()
                            * fbm2(u * 6.0 + 1.5, y_sky * 6.0 + 2.5, 4)
                            * (1.0 - y_sky * 0.75);
                        // Deterministic starfield grid
                        let gx = u * 96.0;
                        let gy = y_sky * 64.0;
                        let cell_x = gx.floor() as i32;
                        let cell_y = gy.floor() as i32;
                        let seed = hash2(cell_x, cell_y);
                        let mut star = 0.0f32;
                        if seed > 0.92 {
                            let sx = hash2(cell_x + 31, cell_y + 17) * 0.7 + 0.15;
                            let sy = hash2(cell_x + 73, cell_y + 41) * 0.7 + 0.15;
                            let fx = gx - cell_x as f32 - sx;
                            let fy = gy - cell_y as f32 - sy;
                            let d2 = fx * fx + fy * fy;
                            let brightness_s = (seed - 0.92) / 0.08;
                            star = (-d2 * 55.0).exp()
                                * (0.45 + 0.55 * brightness_s)
                                * (1.0 - (y_sky - 0.72).max(0.0) * 3.5).clamp(0.0, 1.0);
                        }
                        [
                            (base[0] + band * 0.18 + star * 0.95).clamp(0.0, 1.0),
                            (base[1] + band * 0.20 + star * 0.96).clamp(0.0, 1.0),
                            (base[2] + band * 0.32 + star * 1.0).clamp(0.0, 1.0),
                        ]
                    }
                    BuiltinSkyPreset::OvercastSoft => {
                        let base = lerp3([0.66, 0.70, 0.74], [0.90, 0.91, 0.92], y_sky.powf(0.8));
                        let veil = fbm2(u * 3.8 + 4.0, y_sky * 6.5 + 8.0, 4);
                        lerp3(
                            base,
                            [0.80, 0.82, 0.85],
                            (veil - 0.35).clamp(0.0, 1.0) * 0.45,
                        )
                    }
                };

                let graded = apply_sky_temp_brightness(rgb, temp, bright);
                let px = x * 4;
                out_row[px] = f32_to_u8(graded[0]);
                out_row[px + 1] = f32_to_u8(graded[1]);
                out_row[px + 2] = f32_to_u8(graded[2]);
                out_row[px + 3] = 255;
            }
        });

    let base_tint = match preset {
        BuiltinSkyPreset::GoldenSunset => [1.0, 0.78, 0.56],
        BuiltinSkyPreset::DramaticClouds => [0.72, 0.78, 0.88],
        BuiltinSkyPreset::ClearBlue => [0.78, 0.88, 1.0],
        BuiltinSkyPreset::TwilightStars => [0.55, 0.62, 0.88],
        BuiltinSkyPreset::OvercastSoft => [0.88, 0.89, 0.91],
    };

    SkyLayerRenderResult {
        rgba8: out,
        foreground_tint_rgb: apply_sky_temp_brightness(base_tint, temp, bright * 0.35),
        foreground_match_strength: spec.foreground_match.clamp(0.0, 1.0),
    }
}

// ============================================================================
// Vector Shape & Crisp Full-ASCII Typography Rasterizers
// ============================================================================

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn composite_over_rgba(dst: [f32; 4], src: [f32; 4]) -> [f32; 4] {
    let a_s = src[3].clamp(0.0, 1.0);
    let a_d = dst[3].clamp(0.0, 1.0);
    let out_a = a_s + a_d * (1.0 - a_s);
    if out_a <= 1e-6 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    [
        (src[0] * a_s + dst[0] * a_d * (1.0 - a_s)) / out_a,
        (src[1] * a_s + dst[1] * a_d * (1.0 - a_s)) / out_a,
        (src[2] * a_s + dst[2] * a_d * (1.0 - a_s)) / out_a,
        out_a,
    ]
}

/// Renders an anti-aliased vector shape (`Rectangle`, `Ellipse`, `Line`, or cubic Bezier
/// `CustomPath`) with exact full-bounds geometry, fill, and stroke.
pub fn render_shape_layer(
    kind: &VectorShapeKind,
    fill_rgba: [f32; 4],
    stroke_rgba: [f32; 4],
    stroke_width_px: f32,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let wf = width as f32;
    let hf = height as f32;
    let cx = wf * 0.5;
    let cy = hf * 0.5;
    let min_dim = wf.min(hf);
    let sw = stroke_width_px.max(0.0);

    // Custom cubic Bezier vector path: filled polygon (if closed) + anti-aliased stroked polyline.
    if let VectorShapeKind::CustomPath(path) = kind {
        let mut out = vec![0u8; w * h * 4];
        let poly_uv = path.sample_polyline(12);
        if poly_uv.len() < 2 {
            return out;
        }
        let fill_mask = if path.closed && fill_rgba[3] > 1e-5 && poly_uv.len() >= 3 {
            Some(SelectionState::from_lasso(width, height, &poly_uv))
        } else {
            None
        };
        let pts_px: Vec<[f32; 2]> = poly_uv.iter().map(|&[u, v]| [u * wf, v * hf]).collect();
        let draw_stroke = sw > 0.0 && stroke_rgba[3] > 1e-5;
        let half_sw = sw * 0.5;
        let (min_x, max_x, min_y, max_y) = if draw_stroke {
            let mut x0 = f32::INFINITY;
            let mut x1 = f32::NEG_INFINITY;
            let mut y0 = f32::INFINITY;
            let mut y1 = f32::NEG_INFINITY;
            for &[px, py] in &pts_px {
                x0 = x0.min(px);
                x1 = x1.max(px);
                y0 = y0.min(py);
                y1 = y1.max(py);
            }
            let pad = half_sw + 2.0;
            (x0 - pad, x1 + pad, y0 - pad, y1 + pad)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        out.par_chunks_exact_mut(w * 4)
            .enumerate()
            .for_each(|(y, out_row)| {
                let py = y as f32 + 0.5;
                let row_in_stroke_y = draw_stroke && py >= min_y && py <= max_y;
                for x in 0..w {
                    let mut col = [0.0f32; 4];
                    if let Some(ref fm) = fill_mask {
                        let cov = f32::from(fm.alpha_r8[y * w + x]) / 255.0;
                        if cov > 1e-5 {
                            col = [
                                fill_rgba[0].clamp(0.0, 1.0),
                                fill_rgba[1].clamp(0.0, 1.0),
                                fill_rgba[2].clamp(0.0, 1.0),
                                fill_rgba[3].clamp(0.0, 1.0) * cov,
                            ];
                        }
                    }
                    let px_f = x as f32 + 0.5;
                    if row_in_stroke_y && px_f >= min_x && px_f <= max_x {
                        let mut best = f32::INFINITY;
                        for seg in pts_px.windows(2) {
                            best = best.min(point_segment_dist_uv([px_f, py], seg[0], seg[1]));
                        }
                        if path.closed && pts_px.len() >= 3 {
                            best = best.min(point_segment_dist_uv(
                                [px_f, py],
                                *pts_px.last().expect("non-empty"),
                                pts_px[0],
                            ));
                        }
                        let stroke_cov = smoothstep(0.75, -0.75, best - half_sw);
                        if stroke_cov > 1e-5 {
                            let sc = [
                                stroke_rgba[0].clamp(0.0, 1.0),
                                stroke_rgba[1].clamp(0.0, 1.0),
                                stroke_rgba[2].clamp(0.0, 1.0),
                                stroke_rgba[3].clamp(0.0, 1.0) * stroke_cov,
                            ];
                            col = composite_over_rgba(col, sc);
                        }
                    }
                    let px = x * 4;
                    out_row[px] = f32_to_u8(col[0]);
                    out_row[px + 1] = f32_to_u8(col[1]);
                    out_row[px + 2] = f32_to_u8(col[2]);
                    out_row[px + 3] = f32_to_u8(col[3]);
                }
            });
        return out;
    }

    let stroke_inset = if sw > 0.0 && stroke_rgba[3] > 1e-5 {
        sw * 0.5
    } else {
        0.0
    };
    let is_line_stroke_only = matches!(kind, VectorShapeKind::Line { .. })
        && fill_rgba[3] <= 1e-5
        && stroke_rgba[3] > 1e-5;

    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let py = y as f32 + 0.5;
            for x in 0..w {
                let px_f = x as f32 + 0.5;
                let sd = match *kind {
                    VectorShapeKind::Rectangle { corner_radius_uv } => {
                        let hx = (wf * 0.5 - stroke_inset).max(0.5);
                        let hy = (hf * 0.5 - stroke_inset).max(0.5);
                        let r = (corner_radius_uv.max(0.0) * min_dim).clamp(0.0, hx.min(hy));
                        let qx = (px_f - cx).abs() - (hx - r);
                        let qy = (py - cy).abs() - (hy - r);
                        let ox = qx.max(0.0);
                        let oy = qy.max(0.0);
                        (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
                    }
                    VectorShapeKind::Ellipse => {
                        let rx = (wf * 0.5 - stroke_inset).max(1.0);
                        let ry = (hf * 0.5 - stroke_inset).max(1.0);
                        let nx = (px_f - cx) / rx;
                        let ny = (py - cy) / ry;
                        let f = (nx * nx + ny * ny).sqrt() - 1.0;
                        let gx = nx / rx;
                        let gy = ny / ry;
                        let g = (gx * gx + gy * gy).sqrt();
                        if g > 1e-6 { f / g } else { -rx.min(ry) }
                    }
                    VectorShapeKind::Line {
                        thickness_px,
                        start_uv,
                        end_uv,
                    } => {
                        let half_t = (thickness_px * 0.5).max(0.5);
                        let a = [start_uv[0] * wf, start_uv[1] * hf];
                        let b = [end_uv[0] * wf, end_uv[1] * hf];
                        point_segment_dist_uv([px_f, py], a, b) - half_t
                    }
                    VectorShapeKind::CustomPath(_) => unreachable!(),
                };

                let fill_cov = smoothstep(0.75, -0.75, sd);
                let mut col = if is_line_stroke_only {
                    [
                        stroke_rgba[0].clamp(0.0, 1.0),
                        stroke_rgba[1].clamp(0.0, 1.0),
                        stroke_rgba[2].clamp(0.0, 1.0),
                        stroke_rgba[3].clamp(0.0, 1.0) * fill_cov,
                    ]
                } else {
                    [
                        fill_rgba[0].clamp(0.0, 1.0),
                        fill_rgba[1].clamp(0.0, 1.0),
                        fill_rgba[2].clamp(0.0, 1.0),
                        fill_rgba[3].clamp(0.0, 1.0) * fill_cov,
                    ]
                };

                if !is_line_stroke_only && sw > 0.0 && stroke_rgba[3] > 1e-5 {
                    let stroke_sd = sd.abs() - sw * 0.5;
                    let stroke_cov = smoothstep(0.75, -0.75, stroke_sd);
                    if stroke_cov > 1e-5 {
                        let sc = [
                            stroke_rgba[0].clamp(0.0, 1.0),
                            stroke_rgba[1].clamp(0.0, 1.0),
                            stroke_rgba[2].clamp(0.0, 1.0),
                            stroke_rgba[3].clamp(0.0, 1.0) * stroke_cov,
                        ];
                        col = composite_over_rgba(col, sc);
                    }
                }

                let px = x * 4;
                out_row[px] = f32_to_u8(col[0]);
                out_row[px + 1] = f32_to_u8(col[1]);
                out_row[px + 2] = f32_to_u8(col[2]);
                out_row[px + 3] = f32_to_u8(col[3]);
            }
        });

    out
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FontCacheKey {
    family: String,
    bold: bool,
    italic: bool,
}

#[derive(Clone)]
struct ResolvedTextFont {
    font: FontArc,
    faux_bold: bool,
    faux_italic: bool,
}

fn embedded_fallback_font(mono: bool) -> FontArc {
    static EMBEDDED_SANS: OnceLock<FontArc> = OnceLock::new();
    static EMBEDDED_MONO: OnceLock<FontArc> = OnceLock::new();
    if mono {
        EMBEDDED_MONO
            .get_or_init(|| {
                FontArc::try_from_slice(epaint_default_fonts::HACK_REGULAR)
                    .expect("embedded HACK_REGULAR TTF must parse")
            })
            .clone()
    } else {
        EMBEDDED_SANS
            .get_or_init(|| {
                FontArc::try_from_slice(epaint_default_fonts::UBUNTU_LIGHT)
                    .expect("embedded UBUNTU_LIGHT TTF must parse")
            })
            .clone()
    }
}

fn try_load_font_file(path: &Path) -> Option<FontArc> {
    let bytes = fs::read(path).ok()?;
    FontArc::try_from_vec(bytes).ok()
}

fn system_font_candidates(
    family_lower: &str,
    bold: bool,
    italic: bool,
) -> Vec<(PathBuf, bool, bool)> {
    let mut out = Vec::new();
    let is_serif = family_lower.contains("serif")
        || family_lower.contains("times")
        || family_lower.contains("georgia");
    let is_mono = family_lower.contains("mono")
        || family_lower.contains("consolas")
        || family_lower.contains("courier")
        || family_lower.contains("menlo")
        || family_lower.contains("hack");

    #[cfg(target_os = "windows")]
    {
        let dir = Path::new("C:\\Windows\\Fonts");
        let push_variant =
            |out: &mut Vec<(PathBuf, bool, bool)>, bi: &str, b: &str, i: &str, reg: &str| {
                if bold && italic {
                    out.push((dir.join(bi), false, false));
                }
                if bold {
                    out.push((dir.join(b), false, italic));
                }
                if italic {
                    out.push((dir.join(i), bold, false));
                }
                out.push((dir.join(reg), bold, italic));
            };

        if is_mono {
            push_variant(
                &mut out,
                "consolaz.ttf",
                "consolab.ttf",
                "consolai.ttf",
                "consola.ttf",
            );
            push_variant(
                &mut out,
                "courbi.ttf",
                "courbd.ttf",
                "couri.ttf",
                "cour.ttf",
            );
        } else if is_serif {
            push_variant(
                &mut out,
                "timesbi.ttf",
                "timesbd.ttf",
                "timesi.ttf",
                "times.ttf",
            );
            push_variant(
                &mut out,
                "georgiaz.ttf",
                "georgiab.ttf",
                "georgiai.ttf",
                "georgia.ttf",
            );
        } else {
            if family_lower != "sans" && !family_lower.is_empty() {
                let stem = family_lower.replace(' ', "");
                out.push((dir.join(format!("{stem}.ttf")), bold, italic));
                out.push((dir.join(format!("{stem}.otf")), bold, italic));
            }
            push_variant(
                &mut out,
                "arialbi.ttf",
                "arialbd.ttf",
                "ariali.ttf",
                "arial.ttf",
            );
            push_variant(
                &mut out,
                "segoeuiz.ttf",
                "segoeuib.ttf",
                "segoeuii.ttf",
                "segoeui.ttf",
            );
            push_variant(
                &mut out,
                "calibriz.ttf",
                "calibrib.ttf",
                "calibrii.ttf",
                "calibri.ttf",
            );
        }
    }

    #[cfg(target_os = "macos")]
    {
        let dirs = [
            Path::new("/System/Library/Fonts"),
            Path::new("/System/Library/Fonts/Supplemental"),
            Path::new("/Library/Fonts"),
        ];
        let names: &[(&str, bool, bool)] = if is_mono {
            &[
                ("Courier New Bold Italic.ttf", false, false),
                ("Courier New Bold.ttf", false, italic),
                ("Courier New Italic.ttf", bold, false),
                ("Courier New.ttf", bold, italic),
                ("Andale Mono.ttf", bold, italic),
            ]
        } else if is_serif {
            &[
                ("Times New Roman Bold Italic.ttf", false, false),
                ("Times New Roman Bold.ttf", false, italic),
                ("Times New Roman Italic.ttf", bold, false),
                ("Times New Roman.ttf", bold, italic),
                ("Georgia.ttf", bold, italic),
            ]
        } else {
            &[
                ("Arial Bold Italic.ttf", false, false),
                ("Arial Bold.ttf", false, italic),
                ("Arial Italic.ttf", bold, false),
                ("Arial.ttf", bold, italic),
                ("SFNS.ttf", bold, italic),
            ]
        };
        for &(name, fb, fi) in names {
            let match_style = (bold && italic && !fb && !fi)
                || (bold && !italic && !fb)
                || (!bold && italic && !fi)
                || (!bold && !italic);
            if match_style || fb || fi {
                for dir in dirs {
                    out.push((dir.join(name), fb, fi));
                }
            }
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let roots = [
            Path::new("/usr/share/fonts/truetype/dejavu"),
            Path::new("/usr/share/fonts/truetype/liberation"),
            Path::new("/usr/share/fonts/truetype/ubuntu"),
            Path::new("/usr/share/fonts/TTF"),
        ];
        let push_linux = |out: &mut Vec<(PathBuf, bool, bool)>,
                          root: &Path,
                          bi: &str,
                          b: &str,
                          i: &str,
                          reg: &str| {
            if bold && italic {
                out.push((root.join(bi), false, false));
            }
            if bold {
                out.push((root.join(b), false, italic));
            }
            if italic {
                out.push((root.join(i), bold, false));
            }
            out.push((root.join(reg), bold, italic));
        };
        for root in roots {
            if is_mono {
                push_linux(
                    &mut out,
                    root,
                    "DejaVuSansMono-BoldOblique.ttf",
                    "DejaVuSansMono-Bold.ttf",
                    "DejaVuSansMono-Oblique.ttf",
                    "DejaVuSansMono.ttf",
                );
            } else if is_serif {
                push_linux(
                    &mut out,
                    root,
                    "DejaVuSerif-BoldItalic.ttf",
                    "DejaVuSerif-Bold.ttf",
                    "DejaVuSerif-Italic.ttf",
                    "DejaVuSerif.ttf",
                );
            } else {
                push_linux(
                    &mut out,
                    root,
                    "DejaVuSans-BoldOblique.ttf",
                    "DejaVuSans-Bold.ttf",
                    "DejaVuSans-Oblique.ttf",
                    "DejaVuSans.ttf",
                );
                push_linux(
                    &mut out,
                    root,
                    "LiberationSans-BoldItalic.ttf",
                    "LiberationSans-Bold.ttf",
                    "LiberationSans-Italic.ttf",
                    "LiberationSans-Regular.ttf",
                );
            }
        }
    }

    out
}

fn resolve_text_font(font_family: &str, bold: bool, italic: bool) -> ResolvedTextFont {
    static FONT_CACHE: OnceLock<Mutex<HashMap<FontCacheKey, ResolvedTextFont>>> = OnceLock::new();
    let trimmed = font_family.trim();
    let key = FontCacheKey {
        family: if trimmed.is_empty() {
            "sans".to_owned()
        } else {
            trimmed.to_lowercase()
        },
        bold,
        italic,
    };

    let cache = FONT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(found) = guard.get(&key)
    {
        return found.clone();
    }

    let resolved = (|| {
        // 1. Explicit font file path (.ttf / .otf).
        let explicit = Path::new(trimmed);
        if !trimmed.is_empty()
            && explicit.is_file()
            && let Some(font) = try_load_font_file(explicit)
        {
            return ResolvedTextFont {
                font,
                faux_bold: bold,
                faux_italic: italic,
            };
        }

        // 2. OS system font lookup for family + weight/style.
        for (candidate, faux_bold, faux_italic) in system_font_candidates(&key.family, bold, italic)
        {
            if candidate.is_file()
                && let Some(font) = try_load_font_file(&candidate)
            {
                return ResolvedTextFont {
                    font,
                    faux_bold,
                    faux_italic,
                };
            }
        }

        // 3. Guaranteed embedded TTF fallback (Ubuntu Light / Hack Regular from epaint_default_fonts).
        let is_mono = key.family.contains("mono")
            || key.family.contains("consolas")
            || key.family.contains("courier")
            || key.family.contains("hack");
        ResolvedTextFont {
            font: embedded_fallback_font(is_mono),
            faux_bold: bold,
            faux_italic: italic,
        }
    })();

    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, resolved.clone());
    }
    resolved
}

/// Renders real filled anti-aliased TTF/OTF Unicode typography powered by `ab_glyph` with
/// OS system font resolution (`"Sans"`, `"Serif"`, `"Mono"`, or custom `.ttf`/`.otf` path),
/// embedded `epaint_default_fonts` fallback, bold/italic (real or faux), multi-line `\n` layout,
/// [`TextAlign`], `letter_spacing`, outer stroke, and soft drop shadow.
pub fn render_text_layer(spec: &TextLayerSpec, width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut out = vec![0u8; w * h * 4];
    if spec.text.is_empty() || !spec.font_size_px.is_finite() || spec.font_size_px <= 1.0 {
        return out;
    }

    let font_size = spec.font_size_px.clamp(4.0, 2000.0);
    let resolved = resolve_text_font(&spec.font_family, spec.bold, spec.italic);
    let fallback_sans = embedded_fallback_font(false);
    let fallback_mono = embedded_fallback_font(true);
    let scale = PxScale::from(font_size);
    let scaled_primary = resolved.font.as_scaled(scale);

    let ascent = scaled_primary.ascent();
    let descent = scaled_primary.descent();
    let glyph_height = (ascent - descent).max(font_size * 0.8);
    let line_h = (glyph_height + scaled_primary.line_gap()).max(font_size * 1.18);

    let lines: Vec<&str> = spec.text.split('\n').collect();
    let total_h = (lines.len().saturating_sub(1) as f32) * line_h + glyph_height;
    let first_baseline_y = (height as f32 - total_h) * 0.5 + ascent;

    let pick_font_for_char = |ch: char| -> (&FontArc, GlyphId) {
        let gid = resolved.font.glyph_id(ch);
        if gid != GlyphId(0) || ch.is_whitespace() {
            return (&resolved.font, gid);
        }
        let fb_s = fallback_sans.glyph_id(ch);
        if fb_s != GlyphId(0) {
            return (&fallback_sans, fb_s);
        }
        let fb_m = fallback_mono.glyph_id(ch);
        if fb_m != GlyphId(0) {
            return (&fallback_mono, fb_m);
        }
        (&resolved.font, gid)
    };

    // Rasterize filled glyph coverage into a floating-point alpha buffer.
    let mut cov_buf = vec![0.0f32; w * h];
    let wi = w as i32;
    let hi = h as i32;
    let italic_shear = if resolved.faux_italic { 0.21f32 } else { 0.0 };

    for (li, line) in lines.iter().enumerate() {
        if line.is_empty() {
            continue;
        }
        // Measure line advance width with kerning + letter spacing.
        let mut line_w = 0.0f32;
        let mut prev_gid: Option<(GlyphId, bool)> = None;
        let char_count = line.chars().count();
        for (ci, ch) in line.chars().enumerate() {
            let (font_ref, gid) = pick_font_for_char(ch);
            let is_primary = std::ptr::eq(font_ref, &resolved.font);
            let sc = font_ref.as_scaled(scale);
            if let Some((prev, prev_primary)) = prev_gid
                && is_primary
                && prev_primary
            {
                line_w += sc.kern(prev, gid);
            }
            line_w += sc.h_advance(gid);
            if ci + 1 < char_count {
                line_w += spec.letter_spacing;
            }
            prev_gid = Some((gid, is_primary));
        }

        let start_x = match spec.align {
            TextAlign::Left => width as f32 * 0.08,
            TextAlign::Center => (width as f32 - line_w) * 0.5,
            TextAlign::Right => width as f32 * 0.92 - line_w,
        };
        let baseline_y = first_baseline_y + li as f32 * line_h;

        let mut pen_x = start_x;
        let mut prev_gid: Option<(GlyphId, bool)> = None;
        for ch in line.chars() {
            let (font_ref, gid) = pick_font_for_char(ch);
            let is_primary = std::ptr::eq(font_ref, &resolved.font);
            let sc = font_ref.as_scaled(scale);
            if let Some((prev, prev_primary)) = prev_gid
                && is_primary
                && prev_primary
            {
                pen_x += sc.kern(prev, gid);
            }

            let glyph = gid.with_scale_and_position(scale, point(pen_x, baseline_y));
            if let Some(outlined) = font_ref.outline_glyph(glyph) {
                let bb = outlined.px_bounds();
                let x_min = bb.min.x.floor() as i32;
                let y_min = bb.min.y.floor() as i32;
                outlined.draw(|gx, gy, c| {
                    let cov = c.clamp(0.0, 1.0);
                    if cov <= 1e-4 {
                        return;
                    }
                    let py = y_min + gy as i32;
                    if py < 0 || py >= hi {
                        return;
                    }
                    let base_px = x_min as f32 + gx as f32;
                    if italic_shear > 0.0 {
                        let sheared_x = base_px + (baseline_y - py as f32) * italic_shear;
                        let ix0 = sheared_x.floor() as i32;
                        let frac = sheared_x - ix0 as f32;
                        let w0 = cov * (1.0 - frac);
                        let w1 = cov * frac;
                        if ix0 >= 0 && ix0 < wi {
                            let idx = py as usize * w + ix0 as usize;
                            cov_buf[idx] = 1.0 - (1.0 - cov_buf[idx]) * (1.0 - w0);
                        }
                        if ix0 + 1 >= 0 && ix0 + 1 < wi {
                            let idx = py as usize * w + (ix0 + 1) as usize;
                            cov_buf[idx] = 1.0 - (1.0 - cov_buf[idx]) * (1.0 - w1);
                        }
                    } else {
                        let px = x_min + gx as i32;
                        if px >= 0 && px < wi {
                            let idx = py as usize * w + px as usize;
                            cov_buf[idx] = 1.0 - (1.0 - cov_buf[idx]) * (1.0 - cov);
                        }
                    }
                });
            }

            pen_x += sc.h_advance(gid) + spec.letter_spacing;
            prev_gid = Some((gid, is_primary));
        }
    }

    let mut fill_r8: Vec<u8> = cov_buf.iter().map(|&c| f32_to_u8(c)).collect();

    // Faux-bold thickening when the selected font face lacks a dedicated Bold weight.
    if resolved.faux_bold {
        let bold_r = ((font_size * 0.035).round() as usize).clamp(1, 4);
        let mut thickened = vec![0u8; w * h];
        thickened
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &fill_r8[y * w..(y + 1) * w];
                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let mut m = src_row[x];
                    for d in 1..=bold_r {
                        if x >= d {
                            m = m.max(src_row[x - d]);
                        }
                    }
                    *dst = m;
                }
            });
        fill_r8 = thickened;
    }

    let outline_w = spec.stroke_width_px.max(0.0);
    let has_stroke = outline_w > 0.1 && spec.stroke_color_rgba[3] > 1e-5;
    let stroke_r8: Option<Vec<u8>> = if has_stroke {
        Some(morph_r8_fractional(
            &fill_r8, width, height, outline_w, true,
        ))
    } else {
        None
    };

    let has_shadow = (spec.shadow_offset_px[0].abs() > 0.01
        || spec.shadow_offset_px[1].abs() > 0.01)
        && spec.shadow_color_rgba[3] > 1e-4;
    let shadow_r8: Option<Vec<u8>> = if has_shadow {
        let mut s = stroke_r8.as_ref().unwrap_or(&fill_r8).clone();
        let blur = (font_size * 0.045).clamp(1.0, 5.0);
        gaussian_blur_r8_in_place(&mut s, width, height, blur);
        Some(s)
    } else {
        None
    };

    let fill_col = [
        spec.color_rgba[0].clamp(0.0, 1.0),
        spec.color_rgba[1].clamp(0.0, 1.0),
        spec.color_rgba[2].clamp(0.0, 1.0),
        spec.color_rgba[3].clamp(0.0, 1.0),
    ];
    let stroke_col = [
        spec.stroke_color_rgba[0].clamp(0.0, 1.0),
        spec.stroke_color_rgba[1].clamp(0.0, 1.0),
        spec.stroke_color_rgba[2].clamp(0.0, 1.0),
        spec.stroke_color_rgba[3].clamp(0.0, 1.0),
    ];
    let shadow_col = [
        spec.shadow_color_rgba[0].clamp(0.0, 1.0),
        spec.shadow_color_rgba[1].clamp(0.0, 1.0),
        spec.shadow_color_rgba[2].clamp(0.0, 1.0),
        spec.shadow_color_rgba[3].clamp(0.0, 1.0),
    ];
    let sh_ox = spec.shadow_offset_px[0];
    let sh_oy = spec.shadow_offset_px[1];
    let wf = width as f32;
    let hf = height as f32;

    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            for x in 0..w {
                let idx = y * w + x;
                let mut col = [0.0f32; 4];

                // 1. Soft drop shadow
                if let Some(ref s_map) = shadow_r8 {
                    let sx = x as f32 + 0.5 - sh_ox;
                    let sy = y as f32 + 0.5 - sh_oy;
                    if sx >= 0.0 && sx <= wf && sy >= 0.0 && sy <= hf {
                        let cov = sample_bilinear_r8(s_map, width, height, sx / wf, sy / hf);
                        if cov > 1e-5 {
                            col = composite_over_rgba(
                                col,
                                [
                                    shadow_col[0],
                                    shadow_col[1],
                                    shadow_col[2],
                                    shadow_col[3] * cov,
                                ],
                            );
                        }
                    }
                }

                // 2. Outer stroke
                if let Some(ref st_map) = stroke_r8 {
                    let cov = f32::from(st_map[idx]) / 255.0;
                    if cov > 1e-5 {
                        col = composite_over_rgba(
                            col,
                            [
                                stroke_col[0],
                                stroke_col[1],
                                stroke_col[2],
                                stroke_col[3] * cov,
                            ],
                        );
                    }
                }

                // 3. Main filled Unicode glyph
                let f_cov = f32::from(fill_r8[idx]) / 255.0;
                if f_cov > 1e-5 {
                    col = composite_over_rgba(
                        col,
                        [fill_col[0], fill_col[1], fill_col[2], fill_col[3] * f_cov],
                    );
                }

                let px = x * 4;
                out_row[px] = f32_to_u8(col[0]);
                out_row[px + 1] = f32_to_u8(col[1]);
                out_row[px + 2] = f32_to_u8(col[2]);
                out_row[px + 3] = f32_to_u8(col[3]);
            }
        });

    out
}
// ============================================================================
// Non-Destructive Adjustment Layer Operations
// ============================================================================

fn rgb_to_hsl(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = 0.5 * (max + min);
    let d = max - min;
    if d <= 1e-6 {
        return (0.0, 0.0, l);
    }
    let s = if l > 0.5 {
        d / (2.0 - max - min).max(1e-6)
    } else {
        d / (max + min).max(1e-6)
    };
    let mut h = if (max - r).abs() <= 1e-6 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() <= 1e-6 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h /= 6.0;
    (h.rem_euclid(1.0), s.clamp(0.0, 1.0), l.clamp(0.0, 1.0))
}

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> [f32; 3] {
    if s <= 1e-6 {
        return [l, l, l];
    }
    let q = if l < 0.5 {
        l * (1.0 + s)
    } else {
        l + s - l * s
    };
    let p = 2.0 * l - q;
    let hue_to_rgb = |mut t: f32| -> f32 {
        t = t.rem_euclid(1.0);
        if t < 1.0 / 6.0 {
            p + (q - p) * 6.0 * t
        } else if t < 0.5 {
            q
        } else if t < 2.0 / 3.0 {
            p + (q - p) * (2.0 / 3.0 - t) * 6.0
        } else {
            p
        }
    };
    [
        hue_to_rgb(h + 1.0 / 3.0),
        hue_to_rgb(h),
        hue_to_rgb(h - 1.0 / 3.0),
    ]
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LutCacheKey {
    path: PathBuf,
    len: u64,
    mtime_nanos: u128,
}

type LutCacheEntries = Vec<(LutCacheKey, Arc<Lut3D>)>;

fn get_or_load_lut3d(path: &Path) -> Option<Arc<Lut3D>> {
    static LUT_CACHE: OnceLock<Mutex<LutCacheEntries>> = OnceLock::new();
    let meta = fs::metadata(path).ok()?;
    let key = LutCacheKey {
        path: path.to_path_buf(),
        len: meta.len(),
        mtime_nanos: meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos()),
    };

    let cache = LUT_CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = cache.lock()
        && let Some(pos) = guard.iter().position(|(k, _)| *k == key)
    {
        let entry = guard.remove(pos);
        let arc = Arc::clone(&entry.1);
        guard.push(entry);
        return Some(arc);
    }

    let lut = Arc::new(Lut3D::from_file(path).ok()?);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= LUT3D_CACHE_MAX_ENTRIES {
            guard.remove(0);
        }
        guard.push((key, Arc::clone(&lut)));
    }
    Some(lut)
}

/// Applies a [`ComposeAdjustment`] non-destructively to an `RGBA8` buffer (preserving alpha).
pub fn apply_compose_adjustment(
    rgba8: &mut [u8],
    width: u32,
    height: u32,
    adjustment: &ComposeAdjustment,
) {
    let expected = (width as usize).saturating_mul(height as usize) * 4;
    if expected == 0 || rgba8.len() != expected {
        return;
    }

    // Fast precomputed-LUT / cached-resource adjustment branches:
    match adjustment {
        ComposeAdjustment::Curves {
            rgb,
            red,
            green,
            blue,
        } => {
            let mut lut_r = [0u8; 256];
            let mut lut_g = [0u8; 256];
            let mut lut_b = [0u8; 256];
            for i in 0..256 {
                let x = i as f32 / 255.0;
                lut_r[i] = f32_to_u8(evaluate_curve_points(rgb, evaluate_curve_points(red, x)));
                lut_g[i] = f32_to_u8(evaluate_curve_points(rgb, evaluate_curve_points(green, x)));
                lut_b[i] = f32_to_u8(evaluate_curve_points(rgb, evaluate_curve_points(blue, x)));
            }
            rgba8.par_chunks_exact_mut(4).for_each(|px| {
                px[0] = lut_r[usize::from(px[0])];
                px[1] = lut_g[usize::from(px[1])];
                px[2] = lut_b[usize::from(px[2])];
            });
            return;
        }
        ComposeAdjustment::GradientMap { stops } => {
            if stops.is_empty() {
                return;
            }
            let mut sorted = stops.clone();
            for st in &mut sorted {
                st.pos = if st.pos.is_finite() {
                    st.pos.clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
            sorted.sort_by(|a, b| a.pos.total_cmp(&b.pos));
            let mut lut = [[0.0f32; 4]; 256];
            for (i, entry) in lut.iter_mut().enumerate() {
                let t = i as f32 / 255.0;
                let col = if t <= sorted[0].pos {
                    sorted[0].rgba
                } else if t >= sorted[sorted.len() - 1].pos {
                    sorted[sorted.len() - 1].rgba
                } else {
                    let mut c = sorted[sorted.len() - 1].rgba;
                    for pair in sorted.windows(2) {
                        if t >= pair[0].pos && t <= pair[1].pos {
                            let span = (pair[1].pos - pair[0].pos).max(1e-6);
                            let f = ((t - pair[0].pos) / span).clamp(0.0, 1.0);
                            c = [
                                pair[0].rgba[0] + (pair[1].rgba[0] - pair[0].rgba[0]) * f,
                                pair[0].rgba[1] + (pair[1].rgba[1] - pair[0].rgba[1]) * f,
                                pair[0].rgba[2] + (pair[1].rgba[2] - pair[0].rgba[2]) * f,
                                pair[0].rgba[3] + (pair[1].rgba[3] - pair[0].rgba[3]) * f,
                            ];
                            break;
                        }
                    }
                    c
                };
                *entry = [
                    col[0].clamp(0.0, 1.0),
                    col[1].clamp(0.0, 1.0),
                    col[2].clamp(0.0, 1.0),
                    col[3].clamp(0.0, 1.0),
                ];
            }
            rgba8.par_chunks_exact_mut(4).for_each(|px| {
                let r = f32::from(px[0]) / 255.0;
                let g = f32::from(px[1]) / 255.0;
                let b = f32::from(px[2]) / 255.0;
                let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
                let idx = (luma * 255.0).round() as usize;
                let mapped = lut[idx.min(255)];
                let a = mapped[3];
                px[0] = f32_to_u8(r * (1.0 - a) + mapped[0] * a);
                px[1] = f32_to_u8(g * (1.0 - a) + mapped[1] * a);
                px[2] = f32_to_u8(b * (1.0 - a) + mapped[2] * a);
            });
            return;
        }
        ComposeAdjustment::ColorLookup3D {
            lut_path,
            intensity,
        } => {
            let amt = intensity.clamp(0.0, 1.0);
            if amt <= 1e-5 {
                return;
            }
            let Some(path) = lut_path.as_deref() else {
                return;
            };
            let Some(lut) = get_or_load_lut3d(path) else {
                return;
            };
            rgba8.par_chunks_exact_mut(4).for_each(|px| {
                let orig = [
                    f32::from(px[0]) / 255.0,
                    f32::from(px[1]) / 255.0,
                    f32::from(px[2]) / 255.0,
                ];
                let mapped = lut.sample(orig);
                px[0] = f32_to_u8(orig[0] * (1.0 - amt) + mapped[0] * amt);
                px[1] = f32_to_u8(orig[1] * (1.0 - amt) + mapped[1] * amt);
                px[2] = f32_to_u8(orig[2] * (1.0 - amt) + mapped[2] * amt);
            });
            return;
        }
        _ => {}
    }

    rgba8.par_chunks_exact_mut(4).for_each(|px| {
        let mut r = f32::from(px[0]) / 255.0;
        let mut g = f32::from(px[1]) / 255.0;
        let mut b = f32::from(px[2]) / 255.0;

        match *adjustment {
            ComposeAdjustment::BrightnessContrast {
                brightness,
                contrast,
            } => {
                let slope = (1.0 + contrast.clamp(-1.0, 2.0)).max(0.0);
                r = (r - 0.5) * slope + 0.5 + brightness;
                g = (g - 0.5) * slope + 0.5 + brightness;
                b = (b - 0.5) * slope + 0.5 + brightness;
            }
            ComposeAdjustment::HueSaturation {
                hue_deg,
                saturation,
                lightness,
            } => {
                let (h, s, l) = rgb_to_hsl(r, g, b);
                let nh = (h + hue_deg / 360.0).rem_euclid(1.0);
                let ns = (s * (1.0 + saturation.clamp(-1.0, 2.0))).clamp(0.0, 1.0);
                let nl = (l + lightness.clamp(-1.0, 1.0) * 0.5).clamp(0.0, 1.0);
                let [nr, ng, nb] = hsl_to_rgb(nh, ns, nl);
                r = nr;
                g = ng;
                b = nb;
            }
            ComposeAdjustment::ColorBalance {
                shadows_rgb,
                midtones_rgb,
                highlights_rgb,
            } => {
                let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let w_sh = (1.0 - l).powi(2);
                let w_mid = (4.0 * l * (1.0 - l)).clamp(0.0, 1.0);
                let w_hi = l.powi(2);
                r += 0.35
                    * (shadows_rgb[0] * w_sh + midtones_rgb[0] * w_mid + highlights_rgb[0] * w_hi);
                g += 0.35
                    * (shadows_rgb[1] * w_sh + midtones_rgb[1] * w_mid + highlights_rgb[1] * w_hi);
                b += 0.35
                    * (shadows_rgb[2] * w_sh + midtones_rgb[2] * w_mid + highlights_rgb[2] * w_hi);
            }
            ComposeAdjustment::Levels {
                black_in,
                gamma,
                white_in,
                black_out,
                white_out,
            } => {
                let denom = (white_in - black_in).max(1e-4);
                let inv_g = 1.0 / gamma.clamp(0.1, 10.0);
                let map_ch = |v: f32| -> f32 {
                    let t = ((v - black_in) / denom).clamp(0.0, 1.0);
                    black_out + t.powf(inv_g) * (white_out - black_out)
                };
                r = map_ch(r);
                g = map_ch(g);
                b = map_ch(b);
            }
            ComposeAdjustment::BlackAndWhite {
                weights_rgb,
                tint_rgb,
                tint_amount,
            } => {
                let w_sum = weights_rgb[0] + weights_rgb[1] + weights_rgb[2];
                let (wr, wg, wb) = if w_sum.abs() > 1e-4 {
                    (
                        weights_rgb[0] / w_sum,
                        weights_rgb[1] / w_sum,
                        weights_rgb[2] / w_sum,
                    )
                } else {
                    (0.299, 0.587, 0.114)
                };
                let gray = (r * wr + g * wg + b * wb).clamp(0.0, 1.0);
                let ta = tint_amount.clamp(0.0, 1.0);
                r = gray * (1.0 - ta) + (gray * tint_rgb[0].clamp(0.0, 1.0)) * ta;
                g = gray * (1.0 - ta) + (gray * tint_rgb[1].clamp(0.0, 1.0)) * ta;
                b = gray * (1.0 - ta) + (gray * tint_rgb[2].clamp(0.0, 1.0)) * ta;
            }
            ComposeAdjustment::Invert => {
                r = 1.0 - r;
                g = 1.0 - g;
                b = 1.0 - b;
            }
            ComposeAdjustment::Exposure {
                exposure_ev,
                offset,
                gamma,
            } => {
                let gain = 2.0_f32.powf(exposure_ev.clamp(-10.0, 10.0));
                let inv_g = 1.0 / gamma.clamp(0.1, 10.0);
                r = (r * gain + offset).clamp(0.0, 1.0).powf(inv_g);
                g = (g * gain + offset).clamp(0.0, 1.0).powf(inv_g);
                b = (b * gain + offset).clamp(0.0, 1.0).powf(inv_g);
            }
            ComposeAdjustment::Vibrance {
                vibrance,
                saturation,
            } => {
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let sat = (max_c - min_c).clamp(0.0, 1.0);
                // Protect warm skin hues (~5..50 deg) from oversaturation when boosting vibrance.
                let skin_w = if sat > 1e-4 && r > g && g >= b {
                    let (h, _, _) = rgb_to_hsl(r, g, b);
                    let hue_deg = h * 360.0;
                    let dist_skin = (hue_deg - 24.0).abs().min(360.0 - (hue_deg - 24.0).abs());
                    (1.0 - dist_skin / 32.0).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let skin_protect = if vibrance > 0.0 {
                    1.0 - 0.65 * skin_w
                } else {
                    1.0
                };
                let vib_boost = vibrance.clamp(-1.0, 2.0) * (1.0 - sat) * skin_protect;
                let mult = ((1.0 + saturation.clamp(-1.0, 2.0)) * (1.0 + vib_boost)).max(0.0);
                r = luma + (r - luma) * mult;
                g = luma + (g - luma) * mult;
                b = luma + (b - luma) * mult;
            }
            ComposeAdjustment::ChannelMixer {
                monochrome,
                red_out,
                green_out,
                blue_out,
            } => {
                if monochrome {
                    let gray = (r * red_out[0] + g * red_out[1] + b * red_out[2]).clamp(0.0, 1.0);
                    r = gray;
                    g = gray;
                    b = gray;
                } else {
                    let nr = r * red_out[0] + g * red_out[1] + b * red_out[2];
                    let ng = r * green_out[0] + g * green_out[1] + b * green_out[2];
                    let nb = r * blue_out[0] + g * blue_out[1] + b * blue_out[2];
                    r = nr;
                    g = ng;
                    b = nb;
                }
            }
            ComposeAdjustment::PhotoFilter {
                color_rgb,
                density,
                preserve_luminosity,
            } => {
                let d = density.clamp(0.0, 1.0);
                let orig = [r, g, b];
                let mut tinted = [
                    r * color_rgb[0].clamp(0.0, 1.0),
                    g * color_rgb[1].clamp(0.0, 1.0),
                    b * color_rgb[2].clamp(0.0, 1.0),
                ];
                if preserve_luminosity {
                    tinted = w3c_set_lum(tinted, w3c_lum(orig));
                }
                r = orig[0] * (1.0 - d) + tinted[0] * d;
                g = orig[1] * (1.0 - d) + tinted[1] * d;
                b = orig[2] * (1.0 - d) + tinted[2] * d;
            }
            ComposeAdjustment::Threshold { level } => {
                let thr = f32::from(level) / 255.0;
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let v = if luma >= thr { 1.0 } else { 0.0 };
                r = v;
                g = v;
                b = v;
            }
            ComposeAdjustment::Posterize { levels } => {
                let steps = f32::from(levels.clamp(2, 255)) - 1.0;
                r = (r * steps).round() / steps;
                g = (g * steps).round() / steps;
                b = (b * steps).round() / steps;
            }
            ComposeAdjustment::Curves { .. }
            | ComposeAdjustment::GradientMap { .. }
            | ComposeAdjustment::ColorLookup3D { .. } => unreachable!(),
        }

        px[0] = f32_to_u8(r);
        px[1] = f32_to_u8(g);
        px[2] = f32_to_u8(b);
    });
}

// ============================================================================
// Full Document Compositor & Multi-Layer PSD Extractor
// ============================================================================

/// Final flattened output returned by [`ComposeRenderer::render_document`].
#[derive(Debug, Clone)]
pub struct ComposeRenderOutput {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub merged_rgb8: Vec<u8>,
}

/// Extracted per-layer pixel & mask buffers ready for `rawr_export::encode_psd_multilayer_rgba8`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposePsdLayer {
    pub name: String,
    pub visible: bool,
    pub opacity: u8,
    pub fill_opacity: u8,
    pub clipping: bool,
    pub blend_mode_key: [u8; 4],
    pub rgba8: Vec<u8>,
    pub mask_r8: Option<Vec<u8>>,
    pub mask_inverted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LayerRasterCacheKey {
    layer_id: String,
    content_hash: u64,
    width: u32,
    height: u32,
}

struct CachedLayerRaster {
    rgba8: Arc<Vec<u8>>,
    src_width: u32,
    src_height: u32,
    /// Optional sky harmonization metadata `(foreground_tint_rgb, foreground_match_strength)`.
    sky_meta: Option<([f32; 3], f32)>,
    last_used_seq: u64,
    /// Retains source `Arc<Vec<u8>>` handles while cached so `Arc::make_mut` allocates a new
    /// buffer (new pointer) on mutation and prevents allocator address reuse.
    _pinned_arcs: Vec<Arc<Vec<u8>>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MaskCacheKey {
    layer_id: String,
    mask_ptr: usize,
    mask_len: usize,
    feather_bits: u32,
    inverted: bool,
    width: u32,
    height: u32,
}

struct CachedMaskEntry {
    _source_arc: Arc<Vec<u8>>,
    feathered: Arc<Vec<u8>>,
}

/// Full non-destructive layer compositor combining lazy GPU ping-pong blending, layer groups,
/// clipping-group isolation, layer effects, Blend-If, smart filters, per-layer liquify,
/// per-layer pixel retouch, sky replacement, Unicode typography, vector paths, canvas crop,
/// and multi-layer PSD extraction.
#[derive(Default)]
pub struct ComposeRenderer {
    gpu_blender: ComposeGpuBlender,
    image_cache: ImageLayerCache,
    layer_cache: HashMap<LayerRasterCacheKey, CachedLayerRaster>,
    mask_cache: HashMap<MaskCacheKey, CachedMaskEntry>,
    base_revision: u64,
    cache_seq: u64,
    layer_cache_hits: u64,
    mask_cache_hits: u64,
}

impl ComposeRenderer {
    /// Creates a new compositor with 0 bytes of GPU VRAM allocated.
    pub fn new() -> Self {
        Self::default()
    }

    /// Lazily initializes GPU compositing resources when entering `Compose`.
    pub fn ensure_gpu_initialized(&mut self, device: &wgpu::Device) {
        self.gpu_blender.ensure_gpu_initialized(device);
    }

    /// Frees all GPU compositing pipelines, textures, and cached per-layer raster buffers immediately.
    pub fn release_gpu(&mut self) {
        self.gpu_blender.release_gpu();
        self.layer_cache.clear();
        self.mask_cache.clear();
    }

    /// Returns `true` if GPU compositing pipelines are currently allocated.
    pub fn is_gpu_initialized(&self) -> bool {
        self.gpu_blender.is_gpu_initialized()
    }

    /// Clears the bounded external image layer cache and per-layer raster/mask caches.
    pub fn clear_image_cache(&mut self) {
        self.image_cache.clear();
        self.layer_cache.clear();
        self.mask_cache.clear();
    }

    /// Cumulative number of per-layer raster cache hits across renders.
    pub fn layer_cache_hits(&self) -> u64 {
        self.layer_cache_hits
    }

    /// Cumulative number of feathered mask cache hits across renders.
    pub fn mask_cache_hits(&self) -> u64 {
        self.mask_cache_hits
    }

    /// Sets the caller-managed revision counter for the `raw_base_rgba8` buffer.
    ///
    /// Included in the `SmartRawBase` cache key so localized in-place edits to the base
    /// image immediately invalidate cached rasters without relying solely on sparse byte
    /// fingerprinting.
    pub fn set_base_revision(&mut self, revision: u64) {
        self.base_revision = revision;
    }

    /// Returns the currently configured `SmartRawBase` input revision counter.
    pub fn base_revision(&self) -> u64 {
        self.base_revision
    }

    /// Increments the `SmartRawBase` input revision counter and returns the new revision.
    pub fn bump_base_revision(&mut self) -> u64 {
        self.base_revision = self.base_revision.wrapping_add(1);
        self.base_revision
    }

    fn prune_caches_to_doc(&mut self, doc: &ComposeDocument) {
        let active_ids: HashSet<&str> = doc.layers.iter().map(|l| l.id.as_str()).collect();
        self.layer_cache
            .retain(|k, _| active_ids.contains(k.layer_id.as_str()));
        self.mask_cache
            .retain(|k, _| active_ids.contains(k.layer_id.as_str()));
    }

    /// Renders a [`ComposeDocument`] bottom-to-top over `raw_base_rgba8`, populating both
    /// `rgba8` and flattened `merged_rgb8`.
    ///
    /// Uses [`ComposeGpuBlender`] ping-pong textures when `gpu` is `Some` (keeping consecutive
    /// raster layers on GPU with a single final readback), and the bit-consistent CPU blender when
    /// `gpu` is `None`.
    pub fn render_document(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) -> ComposeRenderOutput {
        self.render_document_internal(doc, raw_base_rgba8, width, height, gpu, true, true)
    }

    /// Renders a [`ComposeDocument`] bottom-to-top over `raw_base_rgba8` and skips building
    /// `merged_rgb8` (`merged_rgb8: Vec::new()`), saving a full-resolution RGB8 allocation and
    /// conversion pass for callers that consume `rgba8` directly (viewport preview, RGBA export).
    pub fn render_document_rgba8(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) -> ComposeRenderOutput {
        self.render_document_internal(doc, raw_base_rgba8, width, height, gpu, true, false)
    }

    /// Renders a [`ComposeDocument`] bottom-to-top in uncropped base-image coordinates
    /// (treating `doc.canvas` as identity so Content-Aware Fill and interactive Crop see the exact
    /// uncropped base-space composite), populating both `rgba8` and `merged_rgb8`.
    pub fn render_document_uncropped(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) -> ComposeRenderOutput {
        self.render_document_internal(doc, raw_base_rgba8, width, height, gpu, false, true)
    }

    /// Renders a [`ComposeDocument`] bottom-to-top in uncropped base-image coordinates while
    /// skipping `merged_rgb8` (`merged_rgb8: Vec::new()`).
    pub fn render_document_uncropped_rgba8(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) -> ComposeRenderOutput {
        self.render_document_internal(doc, raw_base_rgba8, width, height, gpu, false, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_document_internal(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
        apply_canvas: bool,
        build_merged_rgb8: bool,
    ) -> ComposeRenderOutput {
        if width == 0 || height == 0 {
            return ComposeRenderOutput {
                width,
                height,
                rgba8: Vec::new(),
                merged_rgb8: Vec::new(),
            };
        }

        self.prune_caches_to_doc(doc);
        let base_prepared = prepare_raw_base_buffer(doc, raw_base_rgba8, width, height);
        let group_ids: HashSet<&str> = doc
            .layers
            .iter()
            .filter(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
            .map(|l| l.id.as_str())
            .collect();
        let top_level: Vec<usize> = doc
            .layers
            .iter()
            .enumerate()
            .filter(|(_, l)| {
                l.parent_group_id
                    .as_deref()
                    .is_none_or(|pid| !group_ids.contains(pid))
            })
            .map(|(idx, _)| idx)
            .collect();

        let mut acc = Vec::new();
        let mut gpu_resident = false;
        let mut acc_is_empty = true;

        self.render_siblings(
            doc,
            &top_level,
            &group_ids,
            &mut acc,
            &mut gpu_resident,
            &mut acc_is_empty,
            raw_base_rgba8,
            base_prepared.as_ref(),
            width,
            height,
            gpu,
            0,
        );
        self.flush_gpu_to_cpu(&mut acc, &mut gpu_resident, width, height, gpu);

        let (final_rgba, out_w, out_h) = if apply_canvas {
            apply_canvas_crop_straighten(acc, width, height, &doc.canvas)
        } else {
            (acc, width, height)
        };
        let merged_rgb8 = if build_merged_rgb8 {
            flatten_rgba8_to_rgb8(&final_rgba)
        } else {
            Vec::new()
        };
        ComposeRenderOutput {
            width: out_w,
            height: out_h,
            rgba8: final_rgba,
            merged_rgb8,
        }
    }

    /// Extracts per-layer full-canvas RGBA8 pixels, optional full-canvas masks, blend mode keys,
    /// visibility, opacity, fill opacity, clipping flags, and the flattened `merged_rgb8` preview
    /// ready for multi-layer PSD export, honoring tree z-order and non-destructive canvas
    /// crop/straighten geometry. Returns `(out_width, out_height, psd_layers, merged_rgb8)`.
    pub fn render_layers_for_psd(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
    ) -> (u32, u32, Vec<ComposePsdLayer>, Vec<u8>) {
        let pixel_count = (width as usize).saturating_mul(height as usize);
        if width == 0 || height == 0 {
            return (width, height, Vec::new(), Vec::new());
        }

        self.prune_caches_to_doc(doc);
        let base_prepared = prepare_raw_base_buffer(doc, raw_base_rgba8, width, height);
        let group_ids: HashSet<&str> = doc
            .layers
            .iter()
            .filter(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
            .map(|l| l.id.as_str())
            .collect();
        let group_visibility: HashMap<&str, bool> = doc
            .layers
            .iter()
            .filter(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
            .map(|l| (l.id.as_str(), l.visible))
            .collect();
        let group_parent: HashMap<&str, Option<&str>> = doc
            .layers
            .iter()
            .filter(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
            .map(|l| (l.id.as_str(), l.parent_group_id.as_deref()))
            .collect();

        let is_ancestry_visible = |layer: &ComposeLayer| -> bool {
            let mut cur = layer.parent_group_id.as_deref();
            let mut depth = 0usize;
            while let Some(pid) = cur {
                if depth >= 16 {
                    break;
                }
                depth += 1;
                if let Some(&vis) = group_visibility.get(pid)
                    && !vis
                {
                    return false;
                }
                cur = group_parent.get(pid).copied().flatten();
            }
            true
        };

        let mut acc = vec![0u8; pixel_count * 4];
        let mut acc_is_empty = true;
        let mut psd_layers = Vec::with_capacity(doc.layers.len() + 1);

        for idx in compose_layer_tree_order_bottom_to_top(&doc.layers) {
            let layer = &doc.layers[idx];
            if matches!(layer.kind, ComposeLayerKind::Group { .. }) {
                continue;
            }
            let effective_visible = layer.visible && is_ancestry_visible(layer);
            match &layer.kind {
                ComposeLayerKind::Adjustment(adj) => {
                    let mut adjusted = acc.clone();
                    apply_compose_adjustment(&mut adjusted, width, height, adj);
                    for f in &layer.filters {
                        apply_smart_filter(&mut adjusted, width, height, f);
                    }
                    if !layer.effects.is_empty() {
                        adjusted = apply_layer_effects(
                            &adjusted,
                            width,
                            height,
                            &layer.effects,
                            layer.fill_opacity,
                        );
                    }
                    let (m, inv) = self.prepare_full_canvas_mask_cached(
                        &layer.id,
                        layer.mask.as_ref(),
                        width,
                        height,
                    );
                    psd_layers.push(ComposePsdLayer {
                        name: layer.name.clone(),
                        visible: effective_visible,
                        opacity: f32_to_u8(layer.opacity.clamp(0.0, 1.0)),
                        fill_opacity: if layer.effects.is_empty() {
                            f32_to_u8(layer.fill_opacity.clamp(0.0, 1.0))
                        } else {
                            255
                        },
                        clipping: layer.clip_to_below,
                        blend_mode_key: layer.blend_mode.psd_key(),
                        rgba8: adjusted,
                        mask_r8: m,
                        mask_inverted: inv,
                    });
                }
                ComposeLayerKind::SkyReplacement(spec) => {
                    let (sky_arc, foreground_tint_rgb, foreground_match_strength) =
                        self.get_or_prepare_sky_layer(layer, spec, width, height);
                    let full_sky = if !layer.effects.is_empty() || layer.transform.is_identity() {
                        (*sky_arc).clone()
                    } else {
                        transform_layer_to_canvas(
                            sky_arc.as_slice(),
                            width,
                            height,
                            width,
                            height,
                            &layer.transform,
                        )
                    };
                    let (m, inv) = self.prepare_sky_mask_cached(
                        &layer.id,
                        layer.mask.as_ref(),
                        spec,
                        width,
                        height,
                    );

                    // Emit an extra clipped Color/Tint harmonization layer when foreground_match > 0.01
                    // so exported PSDs faithfully match the harmonized preview.
                    if spec.foreground_match > 0.01 {
                        let tint_px = [
                            f32_to_u8(foreground_tint_rgb[0]),
                            f32_to_u8(foreground_tint_rgb[1]),
                            f32_to_u8(foreground_tint_rgb[2]),
                            255,
                        ];
                        let mut tint_rgba = vec![0u8; pixel_count * 4];
                        for chunk in tint_rgba.as_chunks_mut::<4>().0 {
                            chunk.copy_from_slice(&tint_px);
                        }
                        psd_layers.push(ComposePsdLayer {
                            name: format!("{} (Foreground Match)", layer.name),
                            visible: effective_visible,
                            opacity: f32_to_u8(
                                (foreground_match_strength * layer.opacity.clamp(0.0, 1.0) * 0.35)
                                    .clamp(0.0, 1.0),
                            ),
                            fill_opacity: 255,
                            clipping: true,
                            blend_mode_key: BlendMode::Color.psd_key(),
                            rgba8: tint_rgba,
                            mask_r8: Some(m.clone()),
                            mask_inverted: !inv,
                        });
                    }

                    psd_layers.push(ComposePsdLayer {
                        name: layer.name.clone(),
                        visible: effective_visible,
                        opacity: f32_to_u8(layer.opacity.clamp(0.0, 1.0)),
                        fill_opacity: if layer.effects.is_empty() {
                            f32_to_u8(layer.fill_opacity.clamp(0.0, 1.0))
                        } else {
                            255
                        },
                        clipping: layer.clip_to_below,
                        blend_mode_key: layer.blend_mode.psd_key(),
                        rgba8: full_sky,
                        mask_r8: Some(m),
                        mask_inverted: inv,
                    });
                }
                _ => {
                    let full_rgba = if !layer.effects.is_empty() {
                        let (styled_arc, _, _) = self.get_or_prepare_layer_raster(
                            doc,
                            layer,
                            raw_base_rgba8,
                            base_prepared.as_ref(),
                            &acc,
                            width,
                            height,
                        );
                        (*styled_arc).clone()
                    } else if layer_is_unmodified_passthrough(doc, layer) {
                        match &layer.kind {
                            ComposeLayerKind::SmartRawBase => {
                                if layer.transform.is_identity() {
                                    base_prepared.as_ref().to_vec()
                                } else {
                                    transform_layer_to_canvas(
                                        base_prepared.as_ref(),
                                        width,
                                        height,
                                        width,
                                        height,
                                        &layer.transform,
                                    )
                                }
                            }
                            ComposeLayerKind::PixelLayer {
                                width: pw,
                                height: ph,
                                rgba8,
                            } if *pw > 0
                                && *ph > 0
                                && rgba8.len()
                                    == (*pw as usize).saturating_mul(*ph as usize) * 4 =>
                            {
                                if layer.transform.is_identity() && *pw == width && *ph == height {
                                    (**rgba8).clone()
                                } else {
                                    transform_layer_to_canvas(
                                        rgba8.as_slice(),
                                        *pw,
                                        *ph,
                                        width,
                                        height,
                                        &layer.transform,
                                    )
                                }
                            }
                            ComposeLayerKind::ImageFile { path } => {
                                if let Some(img) = self.image_cache.get_or_load(path) {
                                    if layer.transform.is_identity()
                                        && img.width == width
                                        && img.height == height
                                    {
                                        img.rgba8.clone()
                                    } else {
                                        transform_layer_to_canvas(
                                            &img.rgba8,
                                            img.width,
                                            img.height,
                                            width,
                                            height,
                                            &layer.transform,
                                        )
                                    }
                                } else {
                                    vec![0u8; pixel_count * 4]
                                }
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        let (src_arc, sw, sh) = self.get_or_prepare_layer_raster(
                            doc,
                            layer,
                            raw_base_rgba8,
                            base_prepared.as_ref(),
                            &acc,
                            width,
                            height,
                        );
                        if layer.transform.is_identity() && sw == width && sh == height {
                            (*src_arc).clone()
                        } else {
                            transform_layer_to_canvas(
                                src_arc.as_slice(),
                                sw,
                                sh,
                                width,
                                height,
                                &layer.transform,
                            )
                        }
                    };
                    let (m, inv) = self.prepare_full_canvas_mask_linked_cached(
                        &layer.id,
                        layer.mask.as_ref(),
                        width,
                        height,
                        layer.mask_linked,
                        &layer.transform,
                    );
                    psd_layers.push(ComposePsdLayer {
                        name: layer.name.clone(),
                        visible: effective_visible,
                        opacity: f32_to_u8(layer.opacity.clamp(0.0, 1.0)),
                        fill_opacity: if layer.effects.is_empty() {
                            f32_to_u8(layer.fill_opacity.clamp(0.0, 1.0))
                        } else {
                            255
                        },
                        clipping: layer.clip_to_below,
                        blend_mode_key: layer.blend_mode.psd_key(),
                        rgba8: full_rgba,
                        mask_r8: m,
                        mask_inverted: inv,
                    });
                }
            }

            if effective_visible
                && layer.opacity > 1e-5
                && (layer.fill_opacity > 1e-5 || !layer.effects.is_empty())
            {
                let mut dummy_res = false;
                self.composite_leaf_layer(
                    doc,
                    layer,
                    &mut acc,
                    &mut dummy_res,
                    &mut acc_is_empty,
                    raw_base_rgba8,
                    base_prepared.as_ref(),
                    width,
                    height,
                    None,
                    None,
                );
            }
        }

        // Skip the second exact render whenever the document has no groups and no clipping layers
        // (in that common case `acc` is already exact!). When re-rendering IS required, drop `acc`
        // BEFORE allocating `exact_acc` to avoid holding two full-resolution canvases in RAM.
        let needs_exact_rerender = doc
            .layers
            .iter()
            .any(|l| matches!(l.kind, ComposeLayerKind::Group { .. }) || l.clip_to_below);

        let exact_acc = if needs_exact_rerender {
            drop(acc);
            let top_level: Vec<usize> = doc
                .layers
                .iter()
                .enumerate()
                .filter(|(_, l)| {
                    l.parent_group_id
                        .as_deref()
                        .is_none_or(|pid| !group_ids.contains(pid))
                })
                .map(|(idx, _)| idx)
                .collect();
            let mut rerendered = Vec::new();
            let mut dummy_res = false;
            let mut rerender_empty = true;
            self.render_siblings(
                doc,
                &top_level,
                &group_ids,
                &mut rerendered,
                &mut dummy_res,
                &mut rerender_empty,
                raw_base_rgba8,
                base_prepared.as_ref(),
                width,
                height,
                None,
                0,
            );
            ensure_acc_allocated(&mut rerendered, width, height);
            rerendered
        } else {
            acc
        };

        let (exact_acc, out_w, out_h) = if doc.canvas.has_geometry_transform() {
            for psd_layer in &mut psd_layers {
                let (cropped_rgba, _, _) = apply_canvas_crop_straighten(
                    std::mem::take(&mut psd_layer.rgba8),
                    width,
                    height,
                    &doc.canvas,
                );
                psd_layer.rgba8 = cropped_rgba;
                if let Some(mask) = psd_layer.mask_r8.as_ref() {
                    let (_, _, cropped_mask) =
                        apply_canvas_crop_straighten_r8(mask, width, height, &doc.canvas);
                    psd_layer.mask_r8 = Some(cropped_mask);
                }
            }
            apply_canvas_crop_straighten(exact_acc, width, height, &doc.canvas)
        } else {
            (exact_acc, width, height)
        };
        let merged_rgb8 = flatten_rgba8_to_rgb8(&exact_acc);
        (out_w, out_h, psd_layers, merged_rgb8)
    }

    fn flush_gpu_to_cpu(
        &mut self,
        acc: &mut Vec<u8>,
        gpu_resident: &mut bool,
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) {
        if *gpu_resident {
            if let Some((device, queue)) = gpu
                && let Ok(readback) = self.gpu_blender.readback_canvas_gpu(device, queue)
            {
                *acc = readback;
            }
            *gpu_resident = false;
        }
        ensure_acc_allocated(acc, width, height);
    }

    #[allow(clippy::too_many_arguments)]
    fn blend_onto_acc(
        &mut self,
        acc: &mut Vec<u8>,
        gpu_resident: &mut bool,
        acc_is_empty: &mut bool,
        width: u32,
        height: u32,
        src_rgba8: &[u8],
        src_width: u32,
        src_height: u32,
        opts: &BlendLayerOptions<'_>,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) {
        // Direct Layer 0 seed onto an all-zero canvas: upload straight into GPU `ping_tex`
        // (or copy directly into `acc` on CPU) instead of uploading zeros + running a redundant
        // blend shader pass.
        let can_direct_seed = *acc_is_empty
            && !*gpu_resident
            && src_width == width
            && src_height == height
            && opts.blend_mode == BlendMode::Normal
            && (opts.opacity - 1.0).abs() <= 1e-6
            && (opts.fill_opacity - 1.0).abs() <= 1e-6
            && opts.transform.is_identity()
            && opts.mask.is_none()
            && opts.blend_if.is_identity()
            && !opts.clip_to_below;

        if can_direct_seed {
            if let Some((device, queue)) = gpu
                && self
                    .gpu_blender
                    .upload_canvas_gpu(device, queue, src_rgba8, width, height)
                    .is_ok()
            {
                *gpu_resident = true;
                *acc_is_empty = false;
                return;
            }
            acc.resize(src_rgba8.len(), 0);
            acc.copy_from_slice(src_rgba8);
            *acc_is_empty = false;
            return;
        }

        if let Some((device, queue)) = gpu {
            let uploaded = if *gpu_resident {
                Ok(())
            } else {
                ensure_acc_allocated(acc, width, height);
                self.gpu_blender
                    .upload_canvas_gpu(device, queue, acc, width, height)
            };
            if uploaded.is_ok()
                && self
                    .gpu_blender
                    .dispatch_blend_ping_pong(device, queue, src_rgba8, src_width, src_height, opts)
                    .is_ok()
            {
                *gpu_resident = true;
                *acc_is_empty = false;
                return;
            }
            // Fallback to CPU cleanly if GPU dispatch failed.
            self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
        }
        ensure_acc_allocated(acc, width, height);
        *acc = blend_layer_cpu_ex(acc, width, height, src_rgba8, src_width, src_height, opts);
        *acc_is_empty = false;
    }

    #[allow(clippy::too_many_arguments)]
    fn render_siblings(
        &mut self,
        doc: &ComposeDocument,
        siblings: &[usize],
        group_ids: &HashSet<&str>,
        acc: &mut Vec<u8>,
        gpu_resident: &mut bool,
        acc_is_empty: &mut bool,
        raw_base_rgba8: &[u8],
        base_prepared: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
        depth: usize,
    ) {
        if depth >= 16 {
            return;
        }
        let mut pos = 0usize;

        while pos < siblings.len() {
            let base_idx = siblings[pos];
            let base_layer = &doc.layers[base_idx];

            // Collect consecutive `clip_to_below == true` siblings immediately above `base_layer`.
            let mut end = pos + 1;
            while end < siblings.len() && doc.layers[siblings[end]].clip_to_below {
                end += 1;
            }
            let has_clipped = end > pos + 1;

            let base_visible = base_layer.visible
                && base_layer.opacity > 1e-5
                && (base_layer.fill_opacity > 1e-5 || !base_layer.effects.is_empty());
            if !base_visible {
                // Hidden clipping base hides all layers clipped to it as well.
                pos = end;
                continue;
            }

            if !has_clipped {
                self.composite_item(
                    doc,
                    base_layer,
                    group_ids,
                    acc,
                    gpu_resident,
                    acc_is_empty,
                    raw_base_rgba8,
                    base_prepared,
                    width,
                    height,
                    gpu,
                    depth,
                    None,
                );
            } else {
                // Proper Clipping-Group Isolation:
                // Render `base_layer` onto a fresh transparent buffer at Normal/1.0 opacity,
                // then composite each clipped sibling onto `clip_acc` with `clip_to_below = true`
                // so every clipped layer is strictly modulated by `base_layer`'s effective alpha
                // (never leaking onto the opaque canvas below!), then composite `clip_acc` onto `acc`.
                self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                let mut clip_acc = Vec::new();
                let mut clip_gpu_res = false;
                let mut clip_empty = true;
                let base_override = CompositeOverride {
                    blend_mode: BlendMode::Normal,
                    opacity: 1.0,
                    clip_to_below: false,
                    blend_if_identity: true,
                };
                self.composite_item(
                    doc,
                    base_layer,
                    group_ids,
                    &mut clip_acc,
                    &mut clip_gpu_res,
                    &mut clip_empty,
                    raw_base_rgba8,
                    base_prepared,
                    width,
                    height,
                    gpu,
                    depth,
                    Some(base_override),
                );

                for &c_idx in &siblings[pos + 1..end] {
                    let c_layer = &doc.layers[c_idx];
                    if !c_layer.visible
                        || c_layer.opacity <= 1e-5
                        || (c_layer.fill_opacity <= 1e-5 && c_layer.effects.is_empty())
                    {
                        continue;
                    }
                    self.composite_item(
                        doc,
                        c_layer,
                        group_ids,
                        &mut clip_acc,
                        &mut clip_gpu_res,
                        &mut clip_empty,
                        raw_base_rgba8,
                        base_prepared,
                        width,
                        height,
                        gpu,
                        depth,
                        None,
                    );
                }
                self.flush_gpu_to_cpu(&mut clip_acc, &mut clip_gpu_res, width, height, gpu);

                let identity_xform = LayerTransform::default();
                let opts = BlendLayerOptions {
                    blend_mode: base_layer.blend_mode,
                    opacity: base_layer.opacity,
                    fill_opacity: 1.0,
                    clip_to_below: base_layer.clip_to_below,
                    transform: &identity_xform,
                    mask: None,
                    mask_linked: false,
                    blend_if: &base_layer.blend_if,
                };
                self.blend_onto_acc(
                    acc,
                    gpu_resident,
                    acc_is_empty,
                    width,
                    height,
                    &clip_acc,
                    width,
                    height,
                    &opts,
                    gpu,
                );
            }

            pos = end;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn composite_item(
        &mut self,
        doc: &ComposeDocument,
        layer: &ComposeLayer,
        group_ids: &HashSet<&str>,
        acc: &mut Vec<u8>,
        gpu_resident: &mut bool,
        acc_is_empty: &mut bool,
        raw_base_rgba8: &[u8],
        base_prepared: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
        depth: usize,
        override_blend: Option<CompositeOverride>,
    ) {
        if let ComposeLayerKind::Group { pass_through, .. } = &layer.kind {
            let children: Vec<usize> = doc
                .layers
                .iter()
                .enumerate()
                .filter(|(_, l)| l.parent_group_id.as_deref() == Some(layer.id.as_str()))
                .map(|(idx, _)| idx)
                .collect();
            if children.is_empty() {
                return;
            }

            let effective_blend = override_blend.map_or(layer.blend_mode, |o| o.blend_mode);
            let effective_opacity = override_blend.map_or(layer.opacity, |o| o.opacity);
            let effective_clip = override_blend.map_or(layer.clip_to_below, |o| o.clip_to_below);
            let neutral_pass_through = *pass_through
                && override_blend.is_none()
                && effective_blend == BlendMode::Normal
                && (effective_opacity - 1.0).abs() <= 1e-5
                && (layer.fill_opacity - 1.0).abs() <= 1e-5
                && layer.mask.is_none()
                && layer.effects.is_empty()
                && layer.blend_if.is_identity()
                && layer.transform.is_identity()
                && layer.filters.is_empty()
                && !effective_clip;

            let seeded_pass_through = *pass_through
                && !neutral_pass_through
                && effective_blend == BlendMode::Normal
                && layer.transform.is_identity()
                && layer.filters.is_empty()
                && layer.effects.is_empty();

            if neutral_pass_through {
                self.render_siblings(
                    doc,
                    &children,
                    group_ids,
                    acc,
                    gpu_resident,
                    acc_is_empty,
                    raw_base_rgba8,
                    base_prepared,
                    width,
                    height,
                    gpu,
                    depth + 1,
                );
            } else if seeded_pass_through {
                // Pass-Through group with opacity, mask, fill opacity, clip, or Blend-If:
                // Seed the group buffer with the underlying canvas so inner Adjustment layers
                // adjust the live stack below, then blend back pixelwise using the group's
                // effective opacity * mask * Blend-If weight.
                self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                let mut group_acc = acc.clone();
                let mut grp_gpu_res = false;
                let mut grp_empty = *acc_is_empty;
                self.render_siblings(
                    doc,
                    &children,
                    group_ids,
                    &mut group_acc,
                    &mut grp_gpu_res,
                    &mut grp_empty,
                    raw_base_rgba8,
                    base_prepared,
                    width,
                    height,
                    gpu,
                    depth + 1,
                );
                self.flush_gpu_to_cpu(&mut group_acc, &mut grp_gpu_res, width, height, gpu);

                let identity_bif = BlendIfSettings::default();
                let bif = if override_blend.is_some_and(|o| o.blend_if_identity) {
                    &identity_bif
                } else {
                    &layer.blend_if
                };
                let has_blend_if = !bif.is_identity();
                let (mask_opt, mask_inv) = self.prepare_full_canvas_mask_cached(
                    &layer.id,
                    layer.mask.as_ref(),
                    width,
                    height,
                );
                let op_mul = effective_opacity.clamp(0.0, 1.0) * layer.fill_opacity.clamp(0.0, 1.0);
                let w = width as usize;

                acc.par_chunks_exact_mut(w * 4)
                    .enumerate()
                    .for_each(|(y, dst_row)| {
                        let grp_row = &group_acc[y * w * 4..(y + 1) * w * 4];
                        let mask_row = mask_opt.as_ref().map(|m| &m[y * w..(y + 1) * w]);
                        for x in 0..w {
                            let mask_alpha = if let Some(mr) = mask_row {
                                let raw = f32::from(mr[x]) / 255.0;
                                if mask_inv { 1.0 - raw } else { raw }
                            } else {
                                1.0
                            };
                            let px = x * 4;
                            let cb = [
                                f32::from(dst_row[px]) / 255.0,
                                f32::from(dst_row[px + 1]) / 255.0,
                                f32::from(dst_row[px + 2]) / 255.0,
                            ];
                            let cs = [
                                f32::from(grp_row[px]) / 255.0,
                                f32::from(grp_row[px + 1]) / 255.0,
                                f32::from(grp_row[px + 2]) / 255.0,
                            ];
                            let blend_if_alpha = if has_blend_if {
                                bif.evaluate(cs, cb)
                            } else {
                                1.0
                            };
                            let alpha = (op_mul * mask_alpha * blend_if_alpha).clamp(0.0, 1.0);
                            if alpha <= 1e-6 {
                                continue;
                            }
                            let a_d = f32::from(dst_row[px + 3]) / 255.0;
                            let a_g = f32::from(grp_row[px + 3]) / 255.0;
                            if effective_clip {
                                if a_d > 1e-6 {
                                    for c in 0..3 {
                                        dst_row[px + c] =
                                            f32_to_u8(cb[c] * (1.0 - alpha) + cs[c] * alpha);
                                    }
                                }
                            } else {
                                let out_a = a_d * (1.0 - alpha) + a_g * alpha;
                                if out_a > 1e-6 {
                                    let wd = a_d * (1.0 - alpha);
                                    let wg = a_g * alpha;
                                    for c in 0..3 {
                                        dst_row[px + c] =
                                            f32_to_u8((cb[c] * wd + cs[c] * wg) / out_a);
                                    }
                                    dst_row[px + 3] = f32_to_u8(out_a);
                                } else {
                                    dst_row[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                                }
                            }
                        }
                    });
                *acc_is_empty = false;
            } else {
                // Isolated group buffer.
                self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                let mut group_acc = Vec::new();
                let mut grp_gpu_res = false;
                let mut grp_empty = true;
                self.render_siblings(
                    doc,
                    &children,
                    group_ids,
                    &mut group_acc,
                    &mut grp_gpu_res,
                    &mut grp_empty,
                    raw_base_rgba8,
                    base_prepared,
                    width,
                    height,
                    gpu,
                    depth + 1,
                );
                self.flush_gpu_to_cpu(&mut group_acc, &mut grp_gpu_res, width, height, gpu);

                for f in &layer.filters {
                    apply_smart_filter(&mut group_acc, width, height, f);
                }
                let identity_bif = BlendIfSettings::default();
                let bif = if override_blend.is_some_and(|o| o.blend_if_identity) {
                    &identity_bif
                } else {
                    &layer.blend_if
                };

                if !layer.effects.is_empty() {
                    let canvas_grp = if layer.transform.is_identity() {
                        group_acc
                    } else {
                        transform_layer_to_canvas(
                            &group_acc,
                            width,
                            height,
                            width,
                            height,
                            &layer.transform,
                        )
                    };
                    let styled = apply_layer_effects(
                        &canvas_grp,
                        width,
                        height,
                        &layer.effects,
                        layer.fill_opacity,
                    );
                    let (mask_opt, mask_inv) = self.prepare_full_canvas_mask_linked_cached(
                        &layer.id,
                        layer.mask.as_ref(),
                        width,
                        height,
                        layer.mask_linked,
                        &layer.transform,
                    );
                    let mask_ref = mask_opt
                        .as_deref()
                        .map(|buf| (buf, width, height, mask_inv));
                    let identity_xform = LayerTransform::default();
                    let opts = BlendLayerOptions {
                        blend_mode: effective_blend,
                        opacity: effective_opacity,
                        fill_opacity: 1.0,
                        clip_to_below: effective_clip,
                        transform: &identity_xform,
                        mask: mask_ref,
                        mask_linked: false,
                        blend_if: bif,
                    };
                    self.blend_onto_acc(
                        acc,
                        gpu_resident,
                        acc_is_empty,
                        width,
                        height,
                        &styled,
                        width,
                        height,
                        &opts,
                        gpu,
                    );
                } else {
                    let prepared_mask =
                        self.prepare_layer_mask_cached(&layer.id, layer.mask.as_ref());
                    let mask_ref = prepared_mask
                        .as_ref()
                        .map(|(buf, mw, mh, inv)| (buf.as_slice(), *mw, *mh, *inv));
                    let opts = BlendLayerOptions {
                        blend_mode: effective_blend,
                        opacity: effective_opacity,
                        fill_opacity: layer.fill_opacity,
                        clip_to_below: effective_clip,
                        transform: &layer.transform,
                        mask: mask_ref,
                        mask_linked: layer.mask_linked,
                        blend_if: bif,
                    };
                    self.blend_onto_acc(
                        acc,
                        gpu_resident,
                        acc_is_empty,
                        width,
                        height,
                        &group_acc,
                        width,
                        height,
                        &opts,
                        gpu,
                    );
                }
            }
            return;
        }

        self.composite_leaf_layer(
            doc,
            layer,
            acc,
            gpu_resident,
            acc_is_empty,
            raw_base_rgba8,
            base_prepared,
            width,
            height,
            gpu,
            override_blend,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn composite_leaf_layer(
        &mut self,
        doc: &ComposeDocument,
        layer: &ComposeLayer,
        acc: &mut Vec<u8>,
        gpu_resident: &mut bool,
        acc_is_empty: &mut bool,
        raw_base_rgba8: &[u8],
        base_prepared: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
        override_blend: Option<CompositeOverride>,
    ) {
        let effective_blend = override_blend.map_or(layer.blend_mode, |o| o.blend_mode);
        let effective_opacity = override_blend.map_or(layer.opacity, |o| o.opacity);
        let effective_clip = override_blend.map_or(layer.clip_to_below, |o| o.clip_to_below);
        let identity_bif = BlendIfSettings::default();
        let bif = if override_blend.is_some_and(|o| o.blend_if_identity) {
            &identity_bif
        } else {
            &layer.blend_if
        };

        match &layer.kind {
            ComposeLayerKind::Adjustment(adj) => {
                self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                let mut adjusted = acc.clone();
                apply_compose_adjustment(&mut adjusted, width, height, adj);
                for f in &layer.filters {
                    apply_smart_filter(&mut adjusted, width, height, f);
                }
                let eff_fill = if !layer.effects.is_empty() {
                    adjusted = apply_layer_effects(
                        &adjusted,
                        width,
                        height,
                        &layer.effects,
                        layer.fill_opacity,
                    );
                    1.0
                } else {
                    layer.fill_opacity
                };
                let prepared_mask = self.prepare_layer_mask_cached(&layer.id, layer.mask.as_ref());
                let mask_ref = prepared_mask
                    .as_ref()
                    .map(|(buf, mw, mh, inv)| (buf.as_slice(), *mw, *mh, *inv));
                let identity_xform = LayerTransform::default();
                let opts = BlendLayerOptions {
                    blend_mode: effective_blend,
                    opacity: effective_opacity,
                    fill_opacity: eff_fill,
                    clip_to_below: effective_clip,
                    transform: &identity_xform,
                    mask: mask_ref,
                    mask_linked: false,
                    blend_if: bif,
                };
                self.blend_onto_acc(
                    acc,
                    gpu_resident,
                    acc_is_empty,
                    width,
                    height,
                    &adjusted,
                    width,
                    height,
                    &opts,
                    gpu,
                );
            }
            ComposeLayerKind::SkyReplacement(spec) => {
                let (sky_arc, foreground_tint_rgb, foreground_match_strength) =
                    self.get_or_prepare_sky_layer(layer, spec, width, height);
                let (sky_mask, inv) = self.prepare_sky_mask_cached(
                    &layer.id,
                    layer.mask.as_ref(),
                    spec,
                    width,
                    height,
                );

                // Harmonize foreground pixels (where 1 - sky_mask > 0) toward new sky lighting.
                if foreground_match_strength > 1e-4 {
                    self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                    apply_foreground_sky_harmonize(
                        acc,
                        &sky_mask,
                        inv,
                        foreground_tint_rgb,
                        foreground_match_strength * effective_opacity.clamp(0.0, 1.0),
                    );
                }

                let (xform, eff_fill, mask_linked) = if !layer.effects.is_empty() {
                    (LayerTransform::default(), 1.0, false)
                } else {
                    (layer.transform, layer.fill_opacity, layer.mask_linked)
                };

                let opts = BlendLayerOptions {
                    blend_mode: effective_blend,
                    opacity: effective_opacity,
                    fill_opacity: eff_fill,
                    clip_to_below: effective_clip,
                    transform: &xform,
                    mask: Some((sky_mask.as_slice(), width, height, inv)),
                    mask_linked,
                    blend_if: bif,
                };
                self.blend_onto_acc(
                    acc,
                    gpu_resident,
                    acc_is_empty,
                    width,
                    height,
                    sky_arc.as_slice(),
                    width,
                    height,
                    &opts,
                    gpu,
                );
            }
            ComposeLayerKind::Group { .. } => {}
            _ => {
                // Zero-copy fast path for unmodified SmartRawBase, PixelLayer, and ImageFile layers
                // (avoids cloning `base_prepared`, `Arc<Vec<u8>>`, or `Arc<CachedImageLayer>`).
                if layer_is_unmodified_passthrough(doc, layer) {
                    let prepared_mask =
                        self.prepare_layer_mask_cached(&layer.id, layer.mask.as_ref());
                    let mask_ref = prepared_mask
                        .as_ref()
                        .map(|(buf, mw, mh, inv)| (buf.as_slice(), *mw, *mh, *inv));
                    let opts = BlendLayerOptions {
                        blend_mode: effective_blend,
                        opacity: effective_opacity,
                        fill_opacity: layer.fill_opacity,
                        clip_to_below: effective_clip,
                        transform: &layer.transform,
                        mask: mask_ref,
                        mask_linked: layer.mask_linked,
                        blend_if: bif,
                    };
                    match &layer.kind {
                        ComposeLayerKind::SmartRawBase => {
                            self.blend_onto_acc(
                                acc,
                                gpu_resident,
                                acc_is_empty,
                                width,
                                height,
                                base_prepared,
                                width,
                                height,
                                &opts,
                                gpu,
                            );
                            return;
                        }
                        ComposeLayerKind::PixelLayer {
                            width: pw,
                            height: ph,
                            rgba8,
                        } if *pw > 0
                            && *ph > 0
                            && rgba8.len() == (*pw as usize).saturating_mul(*ph as usize) * 4 =>
                        {
                            self.blend_onto_acc(
                                acc,
                                gpu_resident,
                                acc_is_empty,
                                width,
                                height,
                                rgba8.as_slice(),
                                *pw,
                                *ph,
                                &opts,
                                gpu,
                            );
                            return;
                        }
                        ComposeLayerKind::ImageFile { path } => {
                            if let Some(img) = self.image_cache.get_or_load(path) {
                                self.blend_onto_acc(
                                    acc,
                                    gpu_resident,
                                    acc_is_empty,
                                    width,
                                    height,
                                    &img.rgba8,
                                    img.width,
                                    img.height,
                                    &opts,
                                    gpu,
                                );
                                return;
                            }
                        }
                        _ => {}
                    }
                }

                let needs_sample_all = layer_has_sample_all_strokes(doc, layer);
                if needs_sample_all {
                    self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                }
                let (src_arc, sw, sh) = self.get_or_prepare_layer_raster(
                    doc,
                    layer,
                    raw_base_rgba8,
                    base_prepared,
                    acc,
                    width,
                    height,
                );

                if !layer.effects.is_empty() {
                    let (mask_opt, mask_inv) = self.prepare_full_canvas_mask_linked_cached(
                        &layer.id,
                        layer.mask.as_ref(),
                        width,
                        height,
                        layer.mask_linked,
                        &layer.transform,
                    );
                    let mask_ref = mask_opt
                        .as_deref()
                        .map(|buf| (buf, width, height, mask_inv));
                    let identity_xform = LayerTransform::default();
                    let opts = BlendLayerOptions {
                        blend_mode: effective_blend,
                        opacity: effective_opacity,
                        fill_opacity: 1.0,
                        clip_to_below: effective_clip,
                        transform: &identity_xform,
                        mask: mask_ref,
                        mask_linked: false,
                        blend_if: bif,
                    };
                    self.blend_onto_acc(
                        acc,
                        gpu_resident,
                        acc_is_empty,
                        width,
                        height,
                        src_arc.as_slice(),
                        width,
                        height,
                        &opts,
                        gpu,
                    );
                } else {
                    let prepared_mask =
                        self.prepare_layer_mask_cached(&layer.id, layer.mask.as_ref());
                    let mask_ref = prepared_mask
                        .as_ref()
                        .map(|(buf, mw, mh, inv)| (buf.as_slice(), *mw, *mh, *inv));
                    let opts = BlendLayerOptions {
                        blend_mode: effective_blend,
                        opacity: effective_opacity,
                        fill_opacity: layer.fill_opacity,
                        clip_to_below: effective_clip,
                        transform: &layer.transform,
                        mask: mask_ref,
                        mask_linked: layer.mask_linked,
                        blend_if: bif,
                    };
                    self.blend_onto_acc(
                        acc,
                        gpu_resident,
                        acc_is_empty,
                        width,
                        height,
                        src_arc.as_slice(),
                        sw,
                        sh,
                        &opts,
                        gpu,
                    );
                }
            }
        }
    }

    fn insert_layer_cache(&mut self, key: LayerRasterCacheKey, mut entry: CachedLayerRaster) {
        self.cache_seq = self.cache_seq.wrapping_add(1);
        entry.last_used_seq = self.cache_seq;
        // Keep at most one cached entry per layer_id.
        self.layer_cache.retain(|k, _| k.layer_id != key.layer_id);
        if self.layer_cache.len() >= LAYER_CACHE_MAX_ENTRIES
            && let Some(oldest_key) = self
                .layer_cache
                .iter()
                .min_by_key(|(_, v)| v.last_used_seq)
                .map(|(k, _)| k.clone())
        {
            self.layer_cache.remove(&oldest_key);
        }
        self.layer_cache.insert(key, entry);
    }

    fn get_or_prepare_sky_layer(
        &mut self,
        layer: &ComposeLayer,
        spec: &SkyReplacementSpec,
        width: u32,
        height: u32,
    ) -> (Arc<Vec<u8>>, [f32; 3], f32) {
        let content_hash = hash_sky_layer_content(layer, spec);
        let key = LayerRasterCacheKey {
            layer_id: layer.id.clone(),
            content_hash,
            width,
            height,
        };
        if let Some(entry) = self.layer_cache.get_mut(&key) {
            self.cache_seq = self.cache_seq.wrapping_add(1);
            entry.last_used_seq = self.cache_seq;
            self.layer_cache_hits = self.layer_cache_hits.saturating_add(1);
            let (tint, strength) = entry.sky_meta.unwrap_or(([1.0, 1.0, 1.0], 0.0));
            return (Arc::clone(&entry.rgba8), tint, strength);
        }

        let sky = render_sky_replacement_layer(spec, width, height, Some(&mut self.image_cache));
        let mut sky_rgba = sky.rgba8;
        for f in &layer.filters {
            apply_smart_filter(&mut sky_rgba, width, height, f);
        }
        if !layer.effects.is_empty() {
            let canvas_sky = if layer.transform.is_identity() {
                sky_rgba
            } else {
                transform_layer_to_canvas(&sky_rgba, width, height, width, height, &layer.transform)
            };
            sky_rgba = apply_layer_effects(
                &canvas_sky,
                width,
                height,
                &layer.effects,
                layer.fill_opacity,
            );
        }
        let arc = Arc::new(sky_rgba);
        self.insert_layer_cache(
            key,
            CachedLayerRaster {
                rgba8: Arc::clone(&arc),
                src_width: width,
                src_height: height,
                sky_meta: Some((sky.foreground_tint_rgb, sky.foreground_match_strength)),
                last_used_seq: 0,
                _pinned_arcs: Vec::new(),
            },
        );
        (arc, sky.foreground_tint_rgb, sky.foreground_match_strength)
    }

    #[allow(clippy::too_many_arguments)]
    fn get_or_prepare_layer_raster(
        &mut self,
        doc: &ComposeDocument,
        layer: &ComposeLayer,
        raw_base_rgba8: &[u8],
        base_prepared: &[u8],
        acc_canvas: &[u8],
        width: u32,
        height: u32,
    ) -> (Arc<Vec<u8>>, u32, u32) {
        // Bypass cache when strokes sample all underlying layers (`acc_canvas` can change
        // whenever any layer below changes).
        if layer_has_sample_all_strokes(doc, layer) {
            let (mut src_rgba, sw, sh) = self.prepare_raster_layer_pixels(
                doc,
                layer,
                base_prepared,
                acc_canvas,
                width,
                height,
            );
            if !layer.effects.is_empty() {
                let canvas_rgba = if layer.transform.is_identity() && sw == width && sh == height {
                    src_rgba
                } else {
                    transform_layer_to_canvas(&src_rgba, sw, sh, width, height, &layer.transform)
                };
                src_rgba = apply_layer_effects(
                    &canvas_rgba,
                    width,
                    height,
                    &layer.effects,
                    layer.fill_opacity,
                );
                return (Arc::new(src_rgba), width, height);
            }
            return (Arc::new(src_rgba), sw, sh);
        }

        let (content_hash, pinned_arcs) =
            hash_raster_layer_content(doc, layer, raw_base_rgba8, self.base_revision);
        let key = LayerRasterCacheKey {
            layer_id: layer.id.clone(),
            content_hash,
            width,
            height,
        };
        if let Some(entry) = self.layer_cache.get_mut(&key) {
            self.cache_seq = self.cache_seq.wrapping_add(1);
            entry.last_used_seq = self.cache_seq;
            self.layer_cache_hits = self.layer_cache_hits.saturating_add(1);
            return (Arc::clone(&entry.rgba8), entry.src_width, entry.src_height);
        }

        let (mut src_rgba, mut sw, mut sh) =
            self.prepare_raster_layer_pixels(doc, layer, base_prepared, acc_canvas, width, height);
        if !layer.effects.is_empty() {
            let canvas_rgba = if layer.transform.is_identity() && sw == width && sh == height {
                src_rgba
            } else {
                transform_layer_to_canvas(&src_rgba, sw, sh, width, height, &layer.transform)
            };
            src_rgba = apply_layer_effects(
                &canvas_rgba,
                width,
                height,
                &layer.effects,
                layer.fill_opacity,
            );
            sw = width;
            sh = height;
        }
        let arc = Arc::new(src_rgba);
        self.insert_layer_cache(
            key,
            CachedLayerRaster {
                rgba8: Arc::clone(&arc),
                src_width: sw,
                src_height: sh,
                sky_meta: None,
                last_used_seq: 0,
                _pinned_arcs: pinned_arcs,
            },
        );
        (arc, sw, sh)
    }

    fn prepare_layer_mask_cached(
        &mut self,
        layer_id: &str,
        mask: Option<&ComposeLayerMask>,
    ) -> Option<(Arc<Vec<u8>>, u32, u32, bool)> {
        let Some(m) = mask else {
            self.mask_cache.retain(|k, _| k.layer_id != layer_id);
            return None;
        };
        let expected = (m.width as usize).saturating_mul(m.height as usize);
        if m.width == 0 || m.height == 0 || m.alpha_r8.len() != expected {
            self.mask_cache.retain(|k, _| k.layer_id != layer_id);
            return None;
        }
        if !m.feather_px.is_finite() || m.feather_px <= 0.25 {
            self.mask_cache.retain(|k, _| k.layer_id != layer_id);
            return Some((Arc::clone(&m.alpha_r8), m.width, m.height, m.inverted));
        }

        let feather_bits = if m.feather_px == 0.0 {
            0u32
        } else {
            m.feather_px.to_bits()
        };
        let key = MaskCacheKey {
            layer_id: layer_id.to_owned(),
            mask_ptr: Arc::as_ptr(&m.alpha_r8) as usize,
            mask_len: m.alpha_r8.len(),
            feather_bits,
            inverted: m.inverted,
            width: m.width,
            height: m.height,
        };
        if let Some(entry) = self.mask_cache.get(&key) {
            self.mask_cache_hits = self.mask_cache_hits.saturating_add(1);
            return Some((Arc::clone(&entry.feathered), m.width, m.height, m.inverted));
        }

        let mut buf = (*m.alpha_r8).clone();
        gaussian_blur_r8_in_place(&mut buf, m.width, m.height, m.feather_px);
        let feathered = Arc::new(buf);
        self.mask_cache.retain(|k, _| k.layer_id != layer_id);
        self.mask_cache.insert(
            key,
            CachedMaskEntry {
                _source_arc: Arc::clone(&m.alpha_r8),
                feathered: Arc::clone(&feathered),
            },
        );
        Some((feathered, m.width, m.height, m.inverted))
    }

    fn prepare_full_canvas_mask_cached(
        &mut self,
        layer_id: &str,
        mask: Option<&ComposeLayerMask>,
        width: u32,
        height: u32,
    ) -> (Option<Vec<u8>>, bool) {
        let Some((buf, mw, mh, inv)) = self.prepare_layer_mask_cached(layer_id, mask) else {
            return (None, false);
        };
        let full = if mw == width && mh == height {
            (*buf).clone()
        } else {
            resample_r8_bilinear(&buf, mw, mh, width, height)
        };
        (Some(full), inv)
    }

    fn prepare_full_canvas_mask_linked_cached(
        &mut self,
        layer_id: &str,
        mask: Option<&ComposeLayerMask>,
        width: u32,
        height: u32,
        mask_linked: bool,
        transform: &LayerTransform,
    ) -> (Option<Vec<u8>>, bool) {
        let Some((buf, mw, mh, inv)) = self.prepare_layer_mask_cached(layer_id, mask) else {
            return (None, false);
        };
        if !mask_linked || transform.is_identity() {
            let full = if mw == width && mh == height {
                (*buf).clone()
            } else {
                resample_r8_bilinear(&buf, mw, mh, width, height)
            };
            return (Some(full), inv);
        }
        let w = width as usize;
        let h = height as usize;
        let mut out = vec![0u8; w * h];
        out.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let dv = (y as f32 + 0.5) / height as f32;
                for (x, dst) in row.iter_mut().enumerate() {
                    let du = (x as f32 + 0.5) / width as f32;
                    let [su, sv] = transform.inverse_map_uv([du, dv]);
                    if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                        *dst = f32_to_u8(sample_bilinear_r8(&buf, mw, mh, su, sv));
                    }
                }
            });
        (Some(out), inv)
    }

    fn prepare_sky_mask_cached(
        &mut self,
        layer_id: &str,
        mask: Option<&ComposeLayerMask>,
        spec: &SkyReplacementSpec,
        width: u32,
        height: u32,
    ) -> (Vec<u8>, bool) {
        let min_dim = width.min(height) as f32;
        let fade_sigma = spec.edge_fade.clamp(0.0, 1.0) * (min_dim * 0.035).clamp(0.0, 24.0);
        if let (Some(mut full), inv) =
            self.prepare_full_canvas_mask_cached(layer_id, mask, width, height)
        {
            if fade_sigma > 0.25 {
                gaussian_blur_r8_in_place(&mut full, width, height, fade_sigma);
            }
            return (full, inv);
        }

        // Default procedural horizon sky mask when no explicit AI mask is attached.
        let w = width as usize;
        let h = height as usize;
        let horizon = (0.55 + spec.horizon_shift_uv).clamp(0.1, 0.92);
        let band = (0.04 + spec.edge_fade.clamp(0.0, 1.0) * 0.28).max(0.02);
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            let v = (y as f32 + 0.5) / height as f32;
            let alpha = smoothstep(horizon + band * 0.5, horizon - band * 0.5, v);
            let a_u8 = f32_to_u8(alpha);
            out[y * w..(y + 1) * w].fill(a_u8);
        }
        (out, false)
    }

    fn prepare_raster_layer_pixels(
        &mut self,
        doc: &ComposeDocument,
        layer: &ComposeLayer,
        base_prepared: &[u8],
        acc_canvas: &[u8],
        width: u32,
        height: u32,
    ) -> (Vec<u8>, u32, u32) {
        let (mut src_rgba, sw, sh) =
            self.materialize_layer_source(&layer.kind, base_prepared, width, height);

        // Per-layer non-destructive Liquify warp on SmartRawBase, ImageFile, and PixelLayer.
        if matches!(
            layer.kind,
            ComposeLayerKind::SmartRawBase
                | ComposeLayerKind::ImageFile { .. }
                | ComposeLayerKind::PixelLayer { .. }
        ) && let Some(mesh) = layer.liquify.as_ref()
            && !mesh.is_identity()
        {
            src_rgba = apply_liquify_mesh(&src_rgba, sw, sh, mesh);
        }

        // Per-layer non-destructive Retouch strokes (routed by target_layer_id, inverse-mapped
        // through layer.transform so strokes and per-stroke selection masks align pixel-accurately
        // on transformed layers!).
        let strokes = collect_layer_retouch_strokes(doc, layer, sw, sh);
        if !strokes.is_empty() {
            let needs_all = strokes.iter().any(|s| s.sample_all_layers);
            let sample_owned = if needs_all {
                if sw == width && sh == height && layer.transform.is_identity() {
                    None
                } else {
                    Some(resample_canvas_to_layer_space(
                        acc_canvas,
                        width,
                        height,
                        sw,
                        sh,
                        &layer.transform,
                    ))
                }
            } else {
                None
            };
            let sample_ref = if needs_all {
                sample_owned.as_deref().or(Some(acc_canvas))
            } else {
                None
            };
            apply_retouch_strokes_ex(&mut src_rgba, sw, sh, &strokes, sample_ref, None);
        }

        for f in &layer.filters {
            apply_smart_filter(&mut src_rgba, sw, sh, f);
        }
        (src_rgba, sw, sh)
    }

    fn materialize_layer_source(
        &mut self,
        kind: &ComposeLayerKind,
        base_prepared: &[u8],
        width: u32,
        height: u32,
    ) -> (Vec<u8>, u32, u32) {
        let w = width as usize;
        let h = height as usize;
        match kind {
            ComposeLayerKind::SmartRawBase => (base_prepared.to_vec(), width, height),
            ComposeLayerKind::ImageFile { path } => {
                if let Some(img) = self.image_cache.get_or_load(path) {
                    (img.rgba8.clone(), img.width, img.height)
                } else {
                    (vec![0u8; w * h * 4], width, height)
                }
            }
            ComposeLayerKind::PixelLayer {
                width: pw,
                height: ph,
                rgba8,
            } => {
                let expected = (*pw as usize).saturating_mul(*ph as usize) * 4;
                if *pw > 0 && *ph > 0 && rgba8.len() == expected {
                    ((**rgba8).clone(), *pw, *ph)
                } else {
                    (vec![0u8; w * h * 4], width, height)
                }
            }
            ComposeLayerKind::SolidFill { color_rgba } => {
                let px = [
                    f32_to_u8(color_rgba[0]),
                    f32_to_u8(color_rgba[1]),
                    f32_to_u8(color_rgba[2]),
                    f32_to_u8(color_rgba[3]),
                ];
                let mut buf = vec![0u8; w * h * 4];
                for chunk in buf.as_chunks_mut::<4>().0 {
                    chunk.copy_from_slice(&px);
                }
                (buf, width, height)
            }
            ComposeLayerKind::GradientFill {
                start_rgba,
                end_rgba,
                start_uv,
                end_uv,
                radial,
            } => {
                let mut buf = vec![0u8; w * h * 4];
                let dx = end_uv[0] - start_uv[0];
                let dy = end_uv[1] - start_uv[1];
                let len_sq = (dx * dx + dy * dy).max(1e-6);
                let len = len_sq.sqrt();

                buf.par_chunks_exact_mut(w * 4)
                    .enumerate()
                    .for_each(|(y, row)| {
                        let v = (y as f32 + 0.5) / height as f32;
                        for x in 0..w {
                            let u = (x as f32 + 0.5) / width as f32;
                            let t = if *radial {
                                (((u - start_uv[0]).powi(2) + (v - start_uv[1]).powi(2)).sqrt()
                                    / len)
                                    .clamp(0.0, 1.0)
                            } else {
                                (((u - start_uv[0]) * dx + (v - start_uv[1]) * dy) / len_sq)
                                    .clamp(0.0, 1.0)
                            };
                            let px = x * 4;
                            for c in 0..4 {
                                let val = start_rgba[c] + (end_rgba[c] - start_rgba[c]) * t;
                                row[px + c] = f32_to_u8(val);
                            }
                        }
                    });
                (buf, width, height)
            }
            ComposeLayerKind::Text(spec) => (render_text_layer(spec, width, height), width, height),
            ComposeLayerKind::Shape {
                kind,
                fill_rgba,
                stroke_rgba,
                stroke_width_px,
            } => (
                render_shape_layer(
                    kind,
                    *fill_rgba,
                    *stroke_rgba,
                    *stroke_width_px,
                    width,
                    height,
                ),
                width,
                height,
            ),
            ComposeLayerKind::Adjustment(_)
            | ComposeLayerKind::SkyReplacement(_)
            | ComposeLayerKind::Group { .. } => (vec![0u8; w * h * 4], width, height),
        }
    }
}

#[derive(Clone, Copy)]
struct CompositeOverride {
    blend_mode: BlendMode,
    opacity: f32,
    clip_to_below: bool,
    blend_if_identity: bool,
}

#[inline]
fn ensure_acc_allocated(acc: &mut Vec<u8>, width: u32, height: u32) {
    let expected = (width as usize).saturating_mul(height as usize) * 4;
    if acc.len() != expected {
        acc.clear();
        acc.resize(expected, 0);
    }
}

#[inline]
fn hash_f32<H: Hasher>(h: &mut H, v: f32) {
    let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
    bits.hash(h);
}

#[inline]
fn hash_f32_slice<H: Hasher>(h: &mut H, slice: &[f32]) {
    slice.len().hash(h);
    for &v in slice {
        hash_f32(h, v);
    }
}

fn hash_bytes_fingerprint<H: Hasher>(h: &mut H, bytes: &[u8]) {
    (bytes.as_ptr() as usize).hash(h);
    bytes.len().hash(h);
    if bytes.len() <= 65_536 {
        bytes.hash(h);
    } else {
        bytes[..64].hash(h);
        bytes[bytes.len() - 64..].hash(h);
        let step = (bytes.len() - 16) / 256;
        for i in 0..256usize {
            let off = i * step;
            bytes[off..off + 16].hash(h);
        }
    }
}

fn hash_path_metadata<H: Hasher>(h: &mut H, path: &Path) {
    path.hash(h);
    if let Ok(meta) = fs::metadata(path) {
        meta.len().hash(h);
        let mtime_nanos = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0u128, |d| d.as_nanos());
        mtime_nanos.hash(h);
    } else {
        0u64.hash(h);
    }
}

fn hash_layer_transform<H: Hasher>(h: &mut H, t: &LayerTransform) {
    hash_f32_slice(h, &t.offset_uv);
    hash_f32_slice(h, &t.scale);
    hash_f32(h, t.rotation_deg);
    t.flip_h.hash(h);
    t.flip_v.hash(h);
    hash_f32_slice(h, &t.skew);
}

fn hash_smart_filter<H: Hasher>(h: &mut H, f: &SmartFilter) {
    match *f {
        SmartFilter::GaussianBlur { radius_px } => {
            0u8.hash(h);
            hash_f32(h, radius_px);
        }
        SmartFilter::MotionBlur {
            radius_px,
            angle_deg,
        } => {
            1u8.hash(h);
            hash_f32(h, radius_px);
            hash_f32(h, angle_deg);
        }
        SmartFilter::RadialBlur {
            strength,
            center_uv,
        } => {
            2u8.hash(h);
            hash_f32(h, strength);
            hash_f32_slice(h, &center_uv);
        }
        SmartFilter::HighPass { radius_px } => {
            3u8.hash(h);
            hash_f32(h, radius_px);
        }
        SmartFilter::UnsharpMask {
            amount,
            radius_px,
            threshold,
        } => {
            4u8.hash(h);
            hash_f32(h, amount);
            hash_f32(h, radius_px);
            hash_f32(h, threshold);
        }
        SmartFilter::SurfaceBlur {
            radius_px,
            threshold,
        } => {
            5u8.hash(h);
            hash_f32(h, radius_px);
            hash_f32(h, threshold);
        }
    }
}

fn hash_layer_effects<H: Hasher>(h: &mut H, e: &LayerEffects) {
    e.drop_shadow.enabled.hash(h);
    if e.drop_shadow.enabled {
        hash_f32_slice(h, &e.drop_shadow.color_rgba);
        hash_f32_slice(h, &e.drop_shadow.offset_px);
        hash_f32(h, e.drop_shadow.blur_px);
        hash_f32(h, e.drop_shadow.spread_px);
        hash_f32(h, e.drop_shadow.opacity);
    }
    e.outer_glow.enabled.hash(h);
    if e.outer_glow.enabled {
        hash_f32_slice(h, &e.outer_glow.color_rgba);
        hash_f32(h, e.outer_glow.blur_px);
        hash_f32(h, e.outer_glow.spread_px);
        hash_f32(h, e.outer_glow.opacity);
    }
    e.inner_glow.enabled.hash(h);
    if e.inner_glow.enabled {
        hash_f32_slice(h, &e.inner_glow.color_rgba);
        hash_f32(h, e.inner_glow.blur_px);
        hash_f32(h, e.inner_glow.opacity);
    }
    e.stroke.enabled.hash(h);
    if e.stroke.enabled {
        hash_f32_slice(h, &e.stroke.color_rgba);
        hash_f32(h, e.stroke.width_px);
        hash_f32(h, e.stroke.opacity);
    }
    e.color_overlay.enabled.hash(h);
    if e.color_overlay.enabled {
        hash_f32_slice(h, &e.color_overlay.color_rgba);
        hash_f32(h, e.color_overlay.opacity);
    }
}

fn hash_liquify_mesh<H: Hasher>(h: &mut H, mesh: &LiquifyMesh) {
    if mesh.is_identity() {
        0u8.hash(h);
        return;
    }
    1u8.hash(h);
    mesh.grid_w.hash(h);
    mesh.grid_h.hash(h);
    hash_f32_slice(h, &mesh.dx);
    hash_f32_slice(h, &mesh.dy);
}

fn hash_retouch_stroke<H: Hasher>(
    h: &mut H,
    stroke: &RetouchStroke,
    pinned_arcs: &mut Vec<Arc<Vec<u8>>>,
) {
    stroke.id.hash(h);
    hash_f32(h, stroke.radius_uv);
    hash_f32(h, stroke.hardness);
    stroke.target_layer_id.hash(h);
    stroke.sample_all_layers.hash(h);
    stroke.points_uv.len().hash(h);
    for p in &stroke.points_uv {
        hash_f32_slice(h, p);
    }
    if let Some(m) = stroke.selection_mask.as_ref() {
        1u8.hash(h);
        m.width.hash(h);
        m.height.hash(h);
        m.inverted.hash(h);
        hash_f32(h, m.feather_px);
        (Arc::as_ptr(&m.alpha_r8) as usize).hash(h);
        m.alpha_r8.len().hash(h);
        pinned_arcs.push(Arc::clone(&m.alpha_r8));
    } else {
        0u8.hash(h);
    }
    match &stroke.kind {
        RetouchStrokeKind::Dodge { range, exposure } => {
            0u8.hash(h);
            range.hash(h);
            hash_f32(h, *exposure);
        }
        RetouchStrokeKind::Burn { range, exposure } => {
            1u8.hash(h);
            range.hash(h);
            hash_f32(h, *exposure);
        }
        RetouchStrokeKind::Sponge { saturate, flow } => {
            2u8.hash(h);
            saturate.hash(h);
            hash_f32(h, *flow);
        }
        RetouchStrokeKind::CloneStamp { source_uv, opacity } => {
            3u8.hash(h);
            hash_f32_slice(h, source_uv);
            hash_f32(h, *opacity);
        }
        RetouchStrokeKind::HealBrush { source_uv, opacity } => {
            4u8.hash(h);
            hash_f32_slice(h, source_uv);
            hash_f32(h, *opacity);
        }
        RetouchStrokeKind::Paint {
            color_rgba,
            opacity,
        } => {
            5u8.hash(h);
            hash_f32_slice(h, color_rgba);
            hash_f32(h, *opacity);
        }
        RetouchStrokeKind::Erase { opacity } => {
            6u8.hash(h);
            hash_f32(h, *opacity);
        }
        RetouchStrokeKind::PatchTransfer {
            lasso_uv,
            target_offset_uv,
            move_mode,
        } => {
            7u8.hash(h);
            lasso_uv.len().hash(h);
            for p in lasso_uv {
                hash_f32_slice(h, p);
            }
            hash_f32_slice(h, target_offset_uv);
            move_mode.hash(h);
        }
        RetouchStrokeKind::BlurBrush { strength } => {
            8u8.hash(h);
            hash_f32(h, *strength);
        }
        RetouchStrokeKind::SharpenBrush { strength } => {
            9u8.hash(h);
            hash_f32(h, *strength);
        }
        RetouchStrokeKind::SmudgeBrush { strength } => {
            10u8.hash(h);
            hash_f32(h, *strength);
        }
    }
}

fn hash_sky_layer_content(layer: &ComposeLayer, spec: &SkyReplacementSpec) -> u64 {
    let mut h = DefaultHasher::new();
    7u8.hash(&mut h);
    spec.builtin_sky.hash(&mut h);
    hash_f32(&mut h, spec.horizon_shift_uv);
    hash_f32(&mut h, spec.edge_fade);
    hash_f32(&mut h, spec.foreground_match);
    hash_f32(&mut h, spec.temperature_shift);
    hash_f32(&mut h, spec.brightness);
    spec.flip_horizontal.hash(&mut h);
    if let Some(p) = spec.custom_sky_path.as_deref() {
        1u8.hash(&mut h);
        hash_path_metadata(&mut h, p);
    } else {
        0u8.hash(&mut h);
    }
    layer.filters.len().hash(&mut h);
    for f in &layer.filters {
        hash_smart_filter(&mut h, f);
    }
    if !layer.effects.is_empty() {
        1u8.hash(&mut h);
        hash_layer_effects(&mut h, &layer.effects);
        hash_f32(&mut h, layer.fill_opacity);
        hash_layer_transform(&mut h, &layer.transform);
    } else {
        0u8.hash(&mut h);
    }
    h.finish()
}

fn hash_raster_layer_content(
    doc: &ComposeDocument,
    layer: &ComposeLayer,
    raw_base_rgba8: &[u8],
    base_revision: u64,
) -> (u64, Vec<Arc<Vec<u8>>>) {
    let mut h = DefaultHasher::new();
    let mut pinned = Vec::new();
    match &layer.kind {
        ComposeLayerKind::SmartRawBase => {
            0u8.hash(&mut h);
            base_revision.hash(&mut h);
            hash_bytes_fingerprint(&mut h, raw_base_rgba8);
            hash_liquify_mesh(&mut h, &doc.liquify);
        }
        ComposeLayerKind::ImageFile { path } => {
            1u8.hash(&mut h);
            hash_path_metadata(&mut h, path);
        }
        ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8,
        } => {
            2u8.hash(&mut h);
            width.hash(&mut h);
            height.hash(&mut h);
            (Arc::as_ptr(rgba8) as usize).hash(&mut h);
            rgba8.len().hash(&mut h);
            pinned.push(Arc::clone(rgba8));
        }
        ComposeLayerKind::SolidFill { color_rgba } => {
            3u8.hash(&mut h);
            hash_f32_slice(&mut h, color_rgba);
        }
        ComposeLayerKind::GradientFill {
            start_rgba,
            end_rgba,
            start_uv,
            end_uv,
            radial,
        } => {
            4u8.hash(&mut h);
            hash_f32_slice(&mut h, start_rgba);
            hash_f32_slice(&mut h, end_rgba);
            hash_f32_slice(&mut h, start_uv);
            hash_f32_slice(&mut h, end_uv);
            radial.hash(&mut h);
        }
        ComposeLayerKind::Text(spec) => {
            5u8.hash(&mut h);
            spec.text.hash(&mut h);
            hash_f32(&mut h, spec.font_size_px);
            hash_f32_slice(&mut h, &spec.color_rgba);
            spec.align.hash(&mut h);
            hash_f32(&mut h, spec.letter_spacing);
            hash_f32(&mut h, spec.stroke_width_px);
            hash_f32_slice(&mut h, &spec.stroke_color_rgba);
            hash_f32_slice(&mut h, &spec.shadow_offset_px);
            hash_f32_slice(&mut h, &spec.shadow_color_rgba);
            spec.font_family.hash(&mut h);
            spec.bold.hash(&mut h);
            spec.italic.hash(&mut h);
        }
        ComposeLayerKind::Shape {
            kind,
            fill_rgba,
            stroke_rgba,
            stroke_width_px,
        } => {
            6u8.hash(&mut h);
            match kind {
                VectorShapeKind::Rectangle { corner_radius_uv } => {
                    0u8.hash(&mut h);
                    hash_f32(&mut h, *corner_radius_uv);
                }
                VectorShapeKind::Ellipse => {
                    1u8.hash(&mut h);
                }
                VectorShapeKind::Line {
                    thickness_px,
                    start_uv,
                    end_uv,
                } => {
                    2u8.hash(&mut h);
                    hash_f32(&mut h, *thickness_px);
                    hash_f32_slice(&mut h, start_uv);
                    hash_f32_slice(&mut h, end_uv);
                }
                VectorShapeKind::CustomPath(vp) => {
                    3u8.hash(&mut h);
                    vp.closed.hash(&mut h);
                    vp.anchors.len().hash(&mut h);
                    for a in &vp.anchors {
                        hash_f32_slice(&mut h, &a.pos_uv);
                        hash_f32_slice(&mut h, &a.in_handle_uv);
                        hash_f32_slice(&mut h, &a.out_handle_uv);
                    }
                }
            }
            hash_f32_slice(&mut h, fill_rgba);
            hash_f32_slice(&mut h, stroke_rgba);
            hash_f32(&mut h, *stroke_width_px);
        }
        ComposeLayerKind::Adjustment(_)
        | ComposeLayerKind::SkyReplacement(_)
        | ComposeLayerKind::Group { .. } => {
            255u8.hash(&mut h);
        }
    }

    if let Some(mesh) = layer.liquify.as_ref() {
        hash_liquify_mesh(&mut h, mesh);
    } else {
        0u8.hash(&mut h);
    }

    let mut matched_strokes = 0usize;
    for s in &doc.retouch_strokes {
        if layer_matches_stroke(layer, s) {
            matched_strokes += 1;
            hash_retouch_stroke(&mut h, s, &mut pinned);
        }
    }
    matched_strokes.hash(&mut h);
    if matched_strokes > 0 && !layer.transform.is_identity() {
        hash_layer_transform(&mut h, &layer.transform);
    }

    layer.filters.len().hash(&mut h);
    for f in &layer.filters {
        hash_smart_filter(&mut h, f);
    }

    if !layer.effects.is_empty() {
        1u8.hash(&mut h);
        hash_layer_effects(&mut h, &layer.effects);
        hash_f32(&mut h, layer.fill_opacity);
        hash_layer_transform(&mut h, &layer.transform);
    } else {
        0u8.hash(&mut h);
    }

    (h.finish(), pinned)
}

fn layer_is_unmodified_passthrough(doc: &ComposeDocument, layer: &ComposeLayer) -> bool {
    matches!(
        layer.kind,
        ComposeLayerKind::SmartRawBase
            | ComposeLayerKind::PixelLayer { .. }
            | ComposeLayerKind::ImageFile { .. }
    ) && layer.liquify.as_ref().is_none_or(LiquifyMesh::is_identity)
        && layer.filters.is_empty()
        && layer.effects.is_empty()
        && !doc
            .retouch_strokes
            .iter()
            .any(|s| layer_matches_stroke(layer, s))
}

fn prepare_raw_base_buffer<'a>(
    doc: &ComposeDocument,
    raw_base_rgba8: &'a [u8],
    width: u32,
    height: u32,
) -> Cow<'a, [u8]> {
    let expected = (width as usize).saturating_mul(height as usize) * 4;
    if raw_base_rgba8.len() == expected {
        if doc.liquify.is_identity() {
            Cow::Borrowed(raw_base_rgba8)
        } else {
            Cow::Owned(apply_liquify_mesh(
                raw_base_rgba8,
                width,
                height,
                &doc.liquify,
            ))
        }
    } else {
        let mut padded = vec![0u8; expected];
        let copy_len = raw_base_rgba8.len().min(expected);
        padded[..copy_len].copy_from_slice(&raw_base_rgba8[..copy_len]);
        if doc.liquify.is_identity() {
            Cow::Owned(padded)
        } else {
            Cow::Owned(apply_liquify_mesh(&padded, width, height, &doc.liquify))
        }
    }
}

fn layer_matches_stroke(layer: &ComposeLayer, stroke: &RetouchStroke) -> bool {
    match &layer.kind {
        ComposeLayerKind::SmartRawBase => {
            stroke.target_layer_id.is_none()
                || stroke.target_layer_id.as_deref() == Some(layer.id.as_str())
        }
        ComposeLayerKind::ImageFile { .. } | ComposeLayerKind::PixelLayer { .. } => {
            stroke.target_layer_id.as_deref() == Some(layer.id.as_str())
        }
        _ => false,
    }
}

fn layer_has_sample_all_strokes(doc: &ComposeDocument, layer: &ComposeLayer) -> bool {
    doc.retouch_strokes
        .iter()
        .any(|s| s.sample_all_layers && layer_matches_stroke(layer, s))
}

fn collect_layer_retouch_strokes(
    doc: &ComposeDocument,
    layer: &ComposeLayer,
    layer_w: u32,
    layer_h: u32,
) -> Vec<RetouchStroke> {
    let is_ident = layer.transform.is_identity();
    let avg_scale =
        ((layer.transform.scale[0].abs() + layer.transform.scale[1].abs()) * 0.5).max(1e-3);

    doc.retouch_strokes
        .par_iter()
        .filter(|s| layer_matches_stroke(layer, s))
        .map(|s| {
            if is_ident {
                return s.clone();
            }
            let mut mapped = s.clone();
            mapped.points_uv = s
                .points_uv
                .iter()
                .map(|&p| layer.transform.inverse_map_uv(p))
                .collect();
            mapped.radius_uv = s.radius_uv / avg_scale;
            if let Some(mask) = s.selection_mask.as_ref()
                && let Some((buf, mw, mh, inv)) = prepare_layer_mask(Some(mask))
            {
                let lw = layer_w.max(1) as usize;
                let lh = layer_h.max(1) as usize;
                let mut local_alpha = vec![0u8; lw * lh];
                local_alpha
                    .par_chunks_exact_mut(lw)
                    .enumerate()
                    .for_each(|(y, row)| {
                        let v = (y as f32 + 0.5) / lh as f32;
                        for (x, dst) in row.iter_mut().enumerate() {
                            let u = (x as f32 + 0.5) / lw as f32;
                            let [cu, cv] = layer.transform.forward_map_uv([u, v]);
                            if (0.0..=1.0).contains(&cu) && (0.0..=1.0).contains(&cv) {
                                let raw = sample_bilinear_r8(&buf, mw, mh, cu, cv);
                                let val = if inv { 1.0 - raw } else { raw };
                                *dst = f32_to_u8(val);
                            }
                        }
                    });
                mapped.selection_mask = Some(ComposeLayerMask {
                    width: lw as u32,
                    height: lh as u32,
                    inverted: false,
                    feather_px: 0.0,
                    alpha_r8: Arc::new(local_alpha),
                });
            }
            match &mut mapped.kind {
                RetouchStrokeKind::CloneStamp { source_uv, .. }
                | RetouchStrokeKind::HealBrush { source_uv, .. } => {
                    *source_uv = layer.transform.inverse_map_uv(*source_uv);
                }
                RetouchStrokeKind::PatchTransfer {
                    lasso_uv,
                    target_offset_uv,
                    ..
                } => {
                    for pt in lasso_uv.iter_mut() {
                        *pt = layer.transform.inverse_map_uv(*pt);
                    }
                    let o0 = layer.transform.inverse_map_uv([0.5, 0.5]);
                    let o1 = layer
                        .transform
                        .inverse_map_uv([0.5 + target_offset_uv[0], 0.5 + target_offset_uv[1]]);
                    *target_offset_uv = [o1[0] - o0[0], o1[1] - o0[1]];
                }
                _ => {}
            }
            mapped
        })
        .collect()
}

fn resample_canvas_to_layer_space(
    canvas_rgba8: &[u8],
    cw: u32,
    ch: u32,
    lw: u32,
    lh: u32,
    transform: &LayerTransform,
) -> Vec<u8> {
    let w = lw as usize;
    let h = lh as usize;
    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let sv = (y as f32 + 0.5) / lh as f32;
            for x in 0..w {
                let su = (x as f32 + 0.5) / lw as f32;
                let [du, dv] = transform.forward_map_uv([su, sv]);
                if (0.0..=1.0).contains(&du) && (0.0..=1.0).contains(&dv) {
                    let px_val = sample_bilinear_rgba8(canvas_rgba8, cw, ch, du, dv);
                    let px = x * 4;
                    row[px] = f32_to_u8(px_val[0]);
                    row[px + 1] = f32_to_u8(px_val[1]);
                    row[px + 2] = f32_to_u8(px_val[2]);
                    row[px + 3] = f32_to_u8(px_val[3]);
                }
            }
        });
    out
}

/// Returns layer indices in bottom-to-top render tree order matching `render_siblings`.
///
/// Top-level layers appear bottom-to-top, and each [`ComposeLayerKind::Group`] expands its
/// children bottom-to-top right at the group's position immediately before the group's own index
/// (so reversing this list produces exact top-to-bottom Layers panel order with each group header
/// immediately above its children, and filtering out groups yields exact PSD/compositor leaf
/// z-order).
pub fn compose_layer_tree_order_bottom_to_top(layers: &[ComposeLayer]) -> Vec<usize> {
    let group_ids: HashSet<&str> = layers
        .iter()
        .filter(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
        .map(|l| l.id.as_str())
        .collect();
    let top_level: Vec<usize> = layers
        .iter()
        .enumerate()
        .filter(|(_, l)| {
            l.parent_group_id
                .as_deref()
                .is_none_or(|pid| !group_ids.contains(pid))
        })
        .map(|(idx, _)| idx)
        .collect();

    fn visit_siblings(
        layers: &[ComposeLayer],
        siblings: &[usize],
        visited: &mut [bool],
        out: &mut Vec<usize>,
        depth: usize,
    ) {
        if depth >= 16 {
            return;
        }
        for &idx in siblings {
            if visited[idx] {
                continue;
            }
            visited[idx] = true;
            let layer = &layers[idx];
            if matches!(layer.kind, ComposeLayerKind::Group { .. }) {
                let children: Vec<usize> = layers
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.parent_group_id.as_deref() == Some(layer.id.as_str()))
                    .map(|(c_idx, _)| c_idx)
                    .collect();
                visit_siblings(layers, &children, visited, out, depth + 1);
            }
            out.push(idx);
        }
    }

    let mut visited = vec![false; layers.len()];
    let mut out = Vec::with_capacity(layers.len());
    visit_siblings(layers, &top_level, &mut visited, &mut out, 0);
    out
}

fn canvas_crop_rect(canvas: &CanvasCropSpec) -> (f32, f32, f32, f32) {
    if let Some([a, b, c, d]) = canvas.crop_uv {
        let x0 = a.min(c).clamp(0.0, 1.0);
        let x1 = a.max(c).clamp(0.0, 1.0);
        let y0 = b.min(d).clamp(0.0, 1.0);
        let y1 = b.max(d).clamp(0.0, 1.0);
        if x1 > x0 + 1e-4 && y1 > y0 + 1e-4 {
            return (x0, y0, x1, y1);
        }
    }
    (0.0, 0.0, 1.0, 1.0)
}

/// Maps normalized `[0..1]` UV coordinates in the cropped/straightened display canvas back to
/// normalized `[0..1]` UV coordinates in the uncropped base image (`base_w x base_h`), matching
/// `apply_canvas_crop_straighten` pixel-for-pixel.
pub fn cropped_uv_to_base_uv(
    uv: [f32; 2],
    base_w: u32,
    base_h: u32,
    canvas: &CanvasCropSpec,
) -> [f32; 2] {
    if !canvas.has_geometry_transform() {
        return uv;
    }
    let (u0, v0, u1, v1) = canvas_crop_rect(canvas);
    let u = u0 + uv[0] * (u1 - u0);
    let v = v0 + uv[1] * (v1 - v0);
    if canvas.straighten_deg.abs() > 1e-4 && base_w > 0 && base_h > 0 {
        let rad = canvas.straighten_deg.to_radians();
        let cos_r = rad.cos();
        let sin_r = rad.sin();
        let src_wf = base_w as f32;
        let src_hf = base_h as f32;
        let dx_px = (u - 0.5) * src_wf;
        let dy_px = (v - 0.5) * src_hf;
        let rx_px = dx_px * cos_r + dy_px * sin_r;
        let ry_px = -dx_px * sin_r + dy_px * cos_r;
        [rx_px / src_wf + 0.5, ry_px / src_hf + 0.5]
    } else {
        [u, v]
    }
}

/// Maps normalized `[0..1]` UV coordinates in the uncropped base image (`base_w x base_h`) into
/// normalized `[0..1]` UV coordinates in the cropped/straightened display canvas. Exact inverse of
/// [`cropped_uv_to_base_uv`].
pub fn base_uv_to_cropped_uv(
    uv: [f32; 2],
    base_w: u32,
    base_h: u32,
    canvas: &CanvasCropSpec,
) -> [f32; 2] {
    if !canvas.has_geometry_transform() {
        return uv;
    }
    let (u0, v0, u1, v1) = canvas_crop_rect(canvas);
    let (u, v) = if canvas.straighten_deg.abs() > 1e-4 && base_w > 0 && base_h > 0 {
        let rad = canvas.straighten_deg.to_radians();
        let cos_r = rad.cos();
        let sin_r = rad.sin();
        let src_wf = base_w as f32;
        let src_hf = base_h as f32;
        let rx_px = (uv[0] - 0.5) * src_wf;
        let ry_px = (uv[1] - 0.5) * src_hf;
        let dx_px = rx_px * cos_r - ry_px * sin_r;
        let dy_px = rx_px * sin_r + ry_px * cos_r;
        (dx_px / src_wf + 0.5, dy_px / src_hf + 0.5)
    } else {
        (uv[0], uv[1])
    };
    [(u - u0) / (u1 - u0), (v - v0) / (v1 - v0)]
}

/// Applies non-destructive [`CanvasCropSpec`] straighten rotation, `crop_uv`, and optional
/// `canvas_size_override` to the composited RGBA8 canvas.
fn apply_canvas_crop_straighten(
    rgba8: Vec<u8>,
    width: u32,
    height: u32,
    canvas: &CanvasCropSpec,
) -> (Vec<u8>, u32, u32) {
    if !canvas.has_geometry_transform() || width == 0 || height == 0 {
        return (rgba8, width, height);
    }

    let (u0, v0, u1, v1) = canvas_crop_rect(canvas);

    let (out_w, out_h) = match canvas.canvas_size_override {
        Some([ow, oh]) if ow > 0 && oh > 0 => (ow, oh),
        _ => (
            ((u1 - u0) * width as f32).round().max(1.0) as u32,
            ((v1 - v0) * height as f32).round().max(1.0) as u32,
        ),
    };

    let ow = out_w as usize;
    let oh = out_h as usize;

    let mut out = vec![0u8; ow * oh * 4];
    out.par_chunks_exact_mut(ow * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let cv = (y as f32 + 0.5) / out_h as f32;
            for x in 0..ow {
                let cu = (x as f32 + 0.5) / out_w as f32;
                let [su, sv] = cropped_uv_to_base_uv([cu, cv], width, height, canvas);
                if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    let s = sample_bilinear_rgba8(&rgba8, width, height, su, sv);
                    let px = x * 4;
                    out_row[px] = f32_to_u8(s[0]);
                    out_row[px + 1] = f32_to_u8(s[1]);
                    out_row[px + 2] = f32_to_u8(s[2]);
                    out_row[px + 3] = f32_to_u8(s[3]);
                }
            }
        });

    (out, out_w, out_h)
}

/// Applies non-destructive [`CanvasCropSpec`] straighten rotation, `crop_uv`, and optional
/// `canvas_size_override` to an R8 layer/selection mask using the exact same pixel geometry as
/// `apply_canvas_crop_straighten`. Returns `(out_width, out_height, mask_r8)`.
pub fn apply_canvas_crop_straighten_r8(
    mask_r8: &[u8],
    width: u32,
    height: u32,
    canvas: &CanvasCropSpec,
) -> (u32, u32, Vec<u8>) {
    let expected = (width as usize).saturating_mul(height as usize);
    if !canvas.has_geometry_transform() || width == 0 || height == 0 || mask_r8.len() != expected {
        return (width, height, mask_r8.to_vec());
    }

    let (u0, v0, u1, v1) = canvas_crop_rect(canvas);
    let (out_w, out_h) = match canvas.canvas_size_override {
        Some([ow, oh]) if ow > 0 && oh > 0 => (ow, oh),
        _ => (
            ((u1 - u0) * width as f32).round().max(1.0) as u32,
            ((v1 - v0) * height as f32).round().max(1.0) as u32,
        ),
    };

    let ow = out_w as usize;
    let oh = out_h as usize;

    let mut out = vec![0u8; ow * oh];
    out.par_chunks_exact_mut(ow)
        .enumerate()
        .for_each(|(y, out_row)| {
            let cv = (y as f32 + 0.5) / out_h as f32;
            for (x, dst) in out_row.iter_mut().enumerate() {
                let cu = (x as f32 + 0.5) / out_w as f32;
                let [su, sv] = cropped_uv_to_base_uv([cu, cv], width, height, canvas);
                if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    *dst = f32_to_u8(sample_bilinear_r8(mask_r8, width, height, su, sv));
                }
            }
        });

    (out_w, out_h, out)
}

fn prepare_layer_mask(mask: Option<&ComposeLayerMask>) -> Option<(Arc<Vec<u8>>, u32, u32, bool)> {
    let m = mask?;
    let expected = (m.width as usize).saturating_mul(m.height as usize);
    if m.width == 0 || m.height == 0 || m.alpha_r8.len() != expected {
        return None;
    }
    if !m.feather_px.is_finite() || m.feather_px <= 0.25 {
        return Some((Arc::clone(&m.alpha_r8), m.width, m.height, m.inverted));
    }
    let mut buf = (*m.alpha_r8).clone();
    gaussian_blur_r8_in_place(&mut buf, m.width, m.height, m.feather_px);
    Some((Arc::new(buf), m.width, m.height, m.inverted))
}

fn apply_foreground_sky_harmonize(
    acc_rgba8: &mut [u8],
    sky_mask_r8: &[u8],
    mask_inverted: bool,
    tint_rgb: [f32; 3],
    strength: f32,
) {
    let k = strength.clamp(0.0, 1.0) * 0.24;
    if k <= 1e-5 {
        return;
    }
    acc_rgba8
        .par_chunks_exact_mut(4)
        .zip(sky_mask_r8.par_iter())
        .for_each(|(px, &m)| {
            let sky_m = f32::from(m) / 255.0;
            let sky_eff = if mask_inverted { 1.0 - sky_m } else { sky_m };
            let fg_weight = (1.0 - sky_eff).clamp(0.0, 1.0) * k;
            if fg_weight <= 1e-5 {
                return;
            }
            for c in 0..3 {
                let orig = f32::from(px[c]) / 255.0;
                // Gentle multiplicative + ambient tint blend preserving highlights & shadows.
                let tinted = (orig * (0.65 + 0.70 * tint_rgb[c])).clamp(0.0, 1.0);
                px[c] = f32_to_u8(orig * (1.0 - fg_weight) + tinted * fg_weight);
            }
        });
}

fn transform_layer_to_canvas(
    src_rgba8: &[u8],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    transform: &LayerTransform,
) -> Vec<u8> {
    let w = dw as usize;
    let h = dh as usize;
    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let dv = (y as f32 + 0.5) / dh as f32;
            for x in 0..w {
                let du = (x as f32 + 0.5) / dw as f32;
                let [su, sv] = transform.inverse_map_uv([du, dv]);
                if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    let s = sample_bilinear_rgba8(src_rgba8, sw, sh, su, sv);
                    let px = x * 4;
                    out_row[px] = f32_to_u8(s[0]);
                    out_row[px + 1] = f32_to_u8(s[1]);
                    out_row[px + 2] = f32_to_u8(s[2]);
                    out_row[px + 3] = f32_to_u8(s[3]);
                }
            }
        });
    out
}

fn flatten_rgba8_to_rgb8(rgba8: &[u8]) -> Vec<u8> {
    let count = rgba8.len() / 4;
    let mut rgb = vec![0u8; count * 3];
    const CHUNK_PX: usize = 4096;
    rgb.par_chunks_mut(CHUNK_PX * 3)
        .zip(rgba8[..count * 4].par_chunks(CHUNK_PX * 4))
        .for_each(|(dst_chunk, src_chunk)| {
            for (dst, src) in dst_chunk
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(src_chunk.as_chunks::<4>().0)
            {
                let a = src[3];
                if a == 255 {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                } else {
                    let af = f32::from(a) / 255.0;
                    dst[0] = f32_to_u8(f32::from(src[0]) / 255.0 * af);
                    dst[1] = f32_to_u8(f32::from(src[1]) / 255.0 * af);
                    dst[2] = f32_to_u8(f32::from(src[2]) / 255.0 * af);
                }
            }
        });
    rgb
}

// ============================================================================
// Unit & Headless GPU Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HeadlessGpu;
    use rawr_core::LiquifyTool;

    #[test]
    fn compose_all_16_blend_modes_gpu_matches_cpu_reference() {
        let Ok(gpu) = HeadlessGpu::new() else {
            eprintln!(
                "Skipping headless GPU compose test: no hardware or software adapter available"
            );
            return;
        };

        let mut blender = ComposeGpuBlender::new();
        assert!(
            !blender.is_gpu_initialized(),
            "ComposeGpuBlender must allocate 0 VRAM before ensure_gpu_initialized"
        );
        blender.ensure_gpu_initialized(&gpu.device);
        assert!(blender.is_gpu_initialized());

        let (w, h) = (32u32, 32u32);
        let mut dst = vec![0u8; (w * h * 4) as usize];
        let mut src = vec![0u8; (w * h * 4) as usize];
        let mut mask = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let p = i * 4;
                dst[p] = ((x * 8) & 0xFF) as u8;
                dst[p + 1] = ((y * 8) & 0xFF) as u8;
                dst[p + 2] = (((x + y) * 4) & 0xFF) as u8;
                dst[p + 3] = 230;

                src[p] = ((255 - x * 7) & 0xFF) as u8;
                src[p + 1] = (((x * 5 + y * 3) % 256) as u8).max(12);
                src[p + 2] = ((y * 8) & 0xFF) as u8;
                src[p + 3] = if x < 4 { 128 } else { 245 };

                mask[i] = if y < 16 { 255 } else { 140 };
            }
        }

        let xform = LayerTransform {
            offset_uv: [0.03, -0.02],
            scale: [1.1, 0.95],
            rotation_deg: 12.0,
            flip_h: false,
            flip_v: false,
            skew: [0.05, 0.0],
        };

        for mode in BlendMode::ALL {
            let gpu_out = blender
                .blend_layer_gpu(
                    &gpu.device,
                    &gpu.queue,
                    &dst,
                    &src,
                    w,
                    h,
                    mode,
                    0.85,
                    0.9,
                    false,
                    &xform,
                    Some((&mask, w, h, false)),
                )
                .expect("GPU blend should succeed");

            let cpu_out = blend_layer_cpu(
                &dst,
                &src,
                w,
                h,
                mode,
                0.85,
                0.9,
                false,
                &xform,
                Some((&mask, w, h, false)),
            );

            assert_eq!(gpu_out.len(), cpu_out.len());
            let mut max_diff = 0i32;
            for (&g, &c) in gpu_out.iter().zip(cpu_out.iter()) {
                max_diff = max_diff.max((i32::from(g) - i32::from(c)).abs());
            }
            assert!(
                max_diff <= 2,
                "GPU vs CPU mismatch for blend mode {mode:?}: max_diff={max_diff} (> 2/255)"
            );
        }

        // Also verify clip_to_below + inverted mask parity on GPU vs CPU.
        let gpu_clip = blender
            .blend_layer_gpu(
                &gpu.device,
                &gpu.queue,
                &dst,
                &src,
                w,
                h,
                BlendMode::Overlay,
                0.8,
                1.0,
                true,
                &LayerTransform::default(),
                Some((&mask, w, h, true)),
            )
            .expect("GPU clipped blend should succeed");
        let cpu_clip = blend_layer_cpu(
            &dst,
            &src,
            w,
            h,
            BlendMode::Overlay,
            0.8,
            1.0,
            true,
            &LayerTransform::default(),
            Some((&mask, w, h, true)),
        );
        let clip_diff = gpu_clip
            .iter()
            .zip(cpu_clip.iter())
            .map(|(&g, &c)| (i32::from(g) - i32::from(c)).abs())
            .max()
            .unwrap_or(0);
        assert!(
            clip_diff <= 2,
            "GPU vs CPU clipped/inverted mismatch: {clip_diff}"
        );

        // Verify VRAM release resets lazy state cleanly.
        blender.release_gpu();
        assert!(!blender.is_gpu_initialized());
    }

    #[test]
    fn compose_selection_lasso_magic_wand_feather_expand_and_mask_roundtrip() {
        let (w, h) = (64u32, 64u32);

        // 1. Lasso polygon fill covering the center square [0.25..0.75] x [0.25..0.75]
        let poly = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
        let mut lasso = SelectionState::from_lasso(w, h, &poly);
        assert!(!lasso.is_empty());
        assert_eq!(lasso.alpha_r8[(32 * w + 32) as usize], 255);
        assert_eq!(lasso.alpha_r8[(4 * w + 4) as usize], 0);

        // Expand grows outward; contract shrinks inward.
        let count_before = lasso.alpha_r8.iter().filter(|&&a| a > 127).count();
        lasso.expand_contract(4);
        let count_expanded = lasso.alpha_r8.iter().filter(|&&a| a > 127).count();
        assert!(count_expanded > count_before);
        lasso.expand_contract(-8);
        let count_contracted = lasso.alpha_r8.iter().filter(|&&a| a > 127).count();
        assert!(count_contracted < count_before);

        // Feather introduces smooth intermediate edge values (0 < a < 255).
        lasso.feather(3.0);
        assert!(
            lasso.alpha_r8.iter().any(|&a| a > 10 && a < 245),
            "feathered selection must have soft anti-aliased transition values"
        );

        // 2. Magic Wand contiguous vs non-contiguous on a two-island red image
        let mut img = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                let is_left_red = (4..20).contains(&x) && (10..54).contains(&y);
                let is_right_red = (44..60).contains(&x) && (10..54).contains(&y);
                if is_left_red || is_right_red {
                    img[p] = 220;
                    img[p + 1] = 35;
                    img[p + 2] = 35;
                } else {
                    img[p] = 30;
                    img[p + 1] = 160;
                    img[p + 2] = 210;
                }
                img[p + 3] = 255;
            }
        }
        let wand_contig = SelectionState::from_magic_wand(&img, w, h, [0.18, 0.5], 0.15, true);
        assert_eq!(wand_contig.alpha_r8[(32 * w + 12) as usize], 255);
        assert_eq!(
            wand_contig.alpha_r8[(32 * w + 52) as usize],
            0,
            "contiguous magic wand must NOT jump to disconnected right island"
        );

        let wand_global = SelectionState::from_magic_wand(&img, w, h, [0.18, 0.5], 0.15, false);
        assert_eq!(wand_global.alpha_r8[(32 * w + 12) as usize], 255);
        assert_eq!(
            wand_global.alpha_r8[(32 * w + 52) as usize],
            255,
            "non-contiguous magic wand must select both matching islands"
        );

        // 3. Boolean ops, invert, and ComposeLayerMask roundtrip
        let mut combined = wand_global.clone();
        combined.combine(&wand_contig, SelectionOp::Subtract);
        assert_eq!(combined.alpha_r8[(32 * w + 12) as usize], 0);
        assert_eq!(combined.alpha_r8[(32 * w + 52) as usize], 255);

        let mut inv = combined.clone();
        inv.invert();
        assert_eq!(inv.alpha_r8[(32 * w + 12) as usize], 255);
        assert_eq!(inv.alpha_r8[(32 * w + 52) as usize], 0);

        let mask = combined.to_layer_mask();
        assert_eq!(mask.width, w);
        assert_eq!(mask.height, h);
        assert_eq!(mask.alpha_r8.as_slice(), combined.alpha_r8.as_slice());
    }

    #[test]
    fn compose_smart_filters_liquify_retouch_and_sky_replacement_work_end_to_end() {
        let (w, h) = (64u32, 64u32);
        let mut base = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                let sharp_stripe = if x >= 32 { 220 } else { 40 };
                base[p] = sharp_stripe;
                base[p + 1] = 100;
                base[p + 2] = 140;
                base[p + 3] = 255;
            }
        }

        // 1. All 6 SmartFilters execute cleanly and produce expected visual effects.
        let mut gb = base.clone();
        apply_smart_filter(&mut gb, w, h, &SmartFilter::GaussianBlur { radius_px: 3.0 });
        assert!(gb[(32 * w + 31) as usize * 4] > 45);
        assert!(gb[(32 * w + 32) as usize * 4] < 215);

        let mut mb = base.clone();
        apply_smart_filter(
            &mut mb,
            w,
            h,
            &SmartFilter::MotionBlur {
                radius_px: 5.0,
                angle_deg: 0.0,
            },
        );
        assert_ne!(mb, base);

        let mut rb = base.clone();
        apply_smart_filter(
            &mut rb,
            w,
            h,
            &SmartFilter::RadialBlur {
                strength: 0.6,
                center_uv: [0.5, 0.5],
            },
        );
        assert_eq!(rb.len(), base.len());

        let mut hp = base.clone();
        apply_smart_filter(&mut hp, w, h, &SmartFilter::HighPass { radius_px: 3.0 });
        // Flat region far from edge should be near mid-gray 128.
        let flat_r = hp[(32 * w + 4) as usize * 4];
        assert!(
            (i32::from(flat_r) - 128).abs() <= 2,
            "HighPass flat region should be ~128, got {flat_r}"
        );

        let mut usm = base.clone();
        apply_smart_filter(
            &mut usm,
            w,
            h,
            &SmartFilter::UnsharpMask {
                amount: 1.5,
                radius_px: 2.0,
                threshold: 0.02,
            },
        );
        assert!(usm[(32 * w + 32) as usize * 4] >= base[(32 * w + 32) as usize * 4]);

        let mut sb = base.clone();
        apply_smart_filter(
            &mut sb,
            w,
            h,
            &SmartFilter::SurfaceBlur {
                radius_px: 3.0,
                threshold: 0.1,
            },
        );
        assert_eq!(sb.len(), base.len());

        // 2. Liquify mesh warps pixels when non-identity and fast-copies when identity.
        let mut mesh = LiquifyMesh::default();
        assert_eq!(apply_liquify_mesh(&base, w, h, &mesh), base);
        mesh.apply_stroke(LiquifyTool::Push, [0.42, 0.5], [0.58, 0.5], 0.25, 1.0);
        let warped = apply_liquify_mesh(&base, w, h, &mesh);
        assert_ne!(warped, base);

        // 3. Retouch strokes (Dodge, Burn, Sponge, Clone, Heal, Paint, Erase, PatchTransfer)
        let mut retouched = base.clone();
        let strokes = vec![
            RetouchStroke::new(
                1,
                RetouchStrokeKind::Dodge {
                    range: ToneRange::Midtones,
                    exposure: 0.7,
                },
                vec![[0.2, 0.5], [0.25, 0.5]],
                0.1,
                0.5,
            ),
            RetouchStroke::new(
                2,
                RetouchStrokeKind::Burn {
                    range: ToneRange::Midtones,
                    exposure: 0.7,
                },
                vec![[0.75, 0.5]],
                0.1,
                0.5,
            ),
            RetouchStroke::new(
                3,
                RetouchStrokeKind::Sponge {
                    saturate: true,
                    flow: 0.8,
                },
                vec![[0.2, 0.2]],
                0.08,
                0.4,
            ),
            RetouchStroke::new(
                4,
                RetouchStrokeKind::CloneStamp {
                    source_uv: [0.8, 0.2],
                    opacity: 1.0,
                },
                vec![[0.2, 0.8]],
                0.08,
                0.8,
            ),
            RetouchStroke::new(
                5,
                RetouchStrokeKind::HealBrush {
                    source_uv: [0.8, 0.8],
                    opacity: 1.0,
                },
                vec![[0.35, 0.8]],
                0.08,
                0.5,
            ),
            RetouchStroke::new(
                6,
                RetouchStrokeKind::Paint {
                    color_rgba: [0.1, 0.9, 0.2, 1.0],
                    opacity: 0.9,
                },
                vec![[0.5, 0.15]],
                0.06,
                0.9,
            ),
            RetouchStroke::new(
                7,
                RetouchStrokeKind::Erase { opacity: 0.8 },
                vec![[0.9, 0.9]],
                0.06,
                0.8,
            ),
            RetouchStroke::new(
                8,
                RetouchStrokeKind::PatchTransfer {
                    lasso_uv: vec![[0.55, 0.65], [0.7, 0.65], [0.7, 0.8], [0.55, 0.8]],
                    target_offset_uv: [-0.35, 0.0],
                    move_mode: false,
                },
                Vec::new(),
                0.0,
                0.0,
            ),
            RetouchStroke::new(
                9,
                RetouchStrokeKind::PatchTransfer {
                    lasso_uv: vec![[0.6, 0.1], [0.72, 0.1], [0.72, 0.22], [0.6, 0.22]],
                    target_offset_uv: [0.15, 0.1],
                    move_mode: true,
                },
                Vec::new(),
                0.0,
                0.0,
            ),
        ];
        apply_retouch_strokes(&mut retouched, w, h, &strokes);
        // Dodge brightened left region; Burn darkened right region; Clone copied bright R to dark left.
        assert!(retouched[(32 * w + 13) as usize * 4 + 1] > base[(32 * w + 13) as usize * 4 + 1]);
        assert!(retouched[(32 * w + 48) as usize * 4] < base[(32 * w + 48) as usize * 4]);
        assert!(retouched[(51 * w + 13) as usize * 4] > base[(51 * w + 13) as usize * 4] + 80);
        assert!(retouched[(58 * w + 58) as usize * 4 + 3] < 200);

        // 4. All 5 procedural sky presets render distinct non-empty buffers and tints.
        let mut prev_first: Option<Vec<u8>> = None;
        for preset in BuiltinSkyPreset::ALL {
            let spec = SkyReplacementSpec {
                builtin_sky: preset,
                foreground_match: 0.6,
                temperature_shift: 0.15,
                brightness: 0.1,
                ..Default::default()
            };
            let res = render_sky_replacement_layer(&spec, w, h, None);
            assert_eq!(res.rgba8.len(), (w * h * 4) as usize);
            assert!(res.foreground_match_strength > 0.5);
            if let Some(prev) = &prev_first {
                assert_ne!(prev, &res.rgba8, "preset {preset:?} should look distinct");
            }
            prev_first = Some(res.rgba8);
        }

        // 5. End-to-end ComposeRenderer with SkyReplacement + Adjustment + Liquify
        let mut doc = ComposeDocument {
            liquify: mesh,
            ..Default::default()
        };
        doc.layers.push(ComposeLayer {
            id: "sky_1".to_owned(),
            name: "Golden Sky".to_owned(),
            kind: ComposeLayerKind::SkyReplacement(SkyReplacementSpec {
                builtin_sky: BuiltinSkyPreset::GoldenSunset,
                foreground_match: 0.7,
                ..Default::default()
            }),
            ..Default::default()
        });
        doc.layers.push(ComposeLayer {
            id: "adj_1".to_owned(),
            name: "Contrast".to_owned(),
            kind: ComposeLayerKind::Adjustment(ComposeAdjustment::BrightnessContrast {
                brightness: 0.05,
                contrast: 0.2,
            }),
            ..Default::default()
        });
        let mut renderer = ComposeRenderer::new();
        let out = renderer.render_document(&doc, &base, w, h, None);
        assert_eq!(out.rgba8.len(), (w * h * 4) as usize);
        assert_eq!(out.merged_rgb8.len(), (w * h * 3) as usize);
        assert_ne!(out.rgba8, base);
    }

    #[test]
    fn compose_text_shape_and_psd_layer_extraction_produce_valid_buffers() {
        let (w, h) = (128u32, 96u32);
        let base = vec![96u8; (w * h * 4) as usize];

        // 1. Vector shapes: Rectangle, Ellipse, Line
        for shape in [
            VectorShapeKind::Rectangle {
                corner_radius_uv: 0.06,
            },
            VectorShapeKind::Ellipse,
            VectorShapeKind::Line {
                thickness_px: 4.0,
                start_uv: [0.15, 0.5],
                end_uv: [0.85, 0.5],
            },
        ] {
            let rgba = render_shape_layer(
                &shape,
                [0.2, 0.6, 0.9, 0.85],
                [1.0, 1.0, 1.0, 1.0],
                2.0,
                w,
                h,
            );
            assert_eq!(rgba.len(), (w * h * 4) as usize);
            assert!(
                rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 200),
                "shape {shape:?} should rasterize visible opaque pixels"
            );
            assert!(
                rgba.as_chunks::<4>().0.iter().any(|px| px[3] == 0),
                "shape {shape:?} should leave transparent margins"
            );
        }

        // 2. Multi-line typography with stroke + shadow covering full ASCII subset
        let text_spec = TextLayerSpec {
            text: "RAWr 2026!\nStudio: a-z #1".to_owned(),
            font_size_px: 18.0,
            color_rgba: [1.0, 0.95, 0.9, 1.0],
            align: TextAlign::Center,
            letter_spacing: 1.0,
            stroke_width_px: 1.5,
            stroke_color_rgba: [0.05, 0.05, 0.08, 1.0],
            shadow_offset_px: [2.0, 2.0],
            shadow_color_rgba: [0.0, 0.0, 0.0, 0.6],
            ..Default::default()
        };
        let text_rgba = render_text_layer(&text_spec, w, h);
        assert_eq!(text_rgba.len(), (w * h * 4) as usize);
        let visible_px = text_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 180)
            .count();
        assert!(
            visible_px > 100,
            "rendered text should contain >100 opaque glyph pixels, got {visible_px}"
        );

        // Verify all printable ASCII glyphs 33..=126 resolve and outline cleanly in the TTF font.
        let resolved_font = resolve_text_font("Sans", false, false);
        for code in 33u8..=126u8 {
            let ch = code as char;
            let gid = resolved_font.font.glyph_id(ch);
            assert_ne!(
                gid,
                GlyphId(0),
                "ASCII glyph '{ch}' ({code}) must exist in loaded TTF font"
            );
        }

        // 3. Multi-layer PSD layer extraction
        let mut doc = ComposeDocument::default();
        doc.layers.push(ComposeLayer {
            id: "shape_layer".to_owned(),
            name: "Accent Frame".to_owned(),
            blend_mode: BlendMode::Screen,
            opacity: 0.75,
            mask: Some(ComposeLayerMask::solid(32, 24, 200)),
            kind: ComposeLayerKind::Shape {
                kind: VectorShapeKind::Rectangle {
                    corner_radius_uv: 0.04,
                },
                fill_rgba: [0.0, 0.0, 0.0, 0.0],
                stroke_rgba: [1.0, 1.0, 1.0, 1.0],
                stroke_width_px: 3.0,
            },
            ..Default::default()
        });
        doc.layers.push(ComposeLayer {
            id: "text_layer".to_owned(),
            name: "Watermark".to_owned(),
            blend_mode: BlendMode::Overlay,
            opacity: 0.9,
            kind: ComposeLayerKind::Text(text_spec),
            ..Default::default()
        });

        let mut renderer = ComposeRenderer::new();
        let (out_w, out_h, psd_layers, merged_rgb8) =
            renderer.render_layers_for_psd(&doc, &base, w, h);
        assert_eq!((out_w, out_h), (w, h));
        assert_eq!(psd_layers.len(), 3);
        assert_eq!(merged_rgb8.len(), (w * h * 3) as usize);

        assert_eq!(psd_layers[0].name, "RAW Base");
        assert_eq!(psd_layers[0].blend_mode_key, *b"norm");
        assert_eq!(psd_layers[0].rgba8.len(), (w * h * 4) as usize);
        assert!(psd_layers[0].mask_r8.is_none());

        assert_eq!(psd_layers[1].name, "Accent Frame");
        assert_eq!(psd_layers[1].blend_mode_key, *b"scrn");
        assert_eq!(psd_layers[1].rgba8.len(), (w * h * 4) as usize);
        assert_eq!(
            psd_layers[1].mask_r8.as_ref().map(Vec::len),
            Some((w * h) as usize),
            "PSD mask must be resampled cleanly to full canvas dimensions"
        );

        assert_eq!(psd_layers[2].name, "Watermark");
        assert_eq!(psd_layers[2].blend_mode_key, *b"over");
        assert_eq!(psd_layers[2].rgba8.len(), (w * h * 4) as usize);
    }

    #[test]
    fn compose_clipping_group_isolates_against_base_layer_not_opaque_canvas() {
        let (w, h) = (64u32, 64u32);
        // Opaque dark-green RAW Base canvas everywhere.
        let mut base = vec![0u8; (w * h * 4) as usize];
        for px in base.as_chunks_mut::<4>().0 {
            *px = [20, 120, 40, 255];
        }

        // Small centered ellipse (scale 0.5) on a transparent layer, followed by a
        // solid bright-blue layer AND an Invert adjustment BOTH clipped to the ellipse.
        let mut doc = ComposeDocument::default();
        doc.layers.push(ComposeLayer {
            id: "circle_base".to_owned(),
            name: "Circle Base".to_owned(),
            transform: LayerTransform {
                scale: [0.45, 0.45],
                ..Default::default()
            },
            kind: ComposeLayerKind::Shape {
                kind: VectorShapeKind::Ellipse,
                fill_rgba: [1.0, 0.0, 0.0, 1.0],
                stroke_rgba: [0.0, 0.0, 0.0, 0.0],
                stroke_width_px: 0.0,
            },
            ..Default::default()
        });
        doc.layers.push(ComposeLayer {
            id: "clipped_blue".to_owned(),
            name: "Clipped Blue".to_owned(),
            clip_to_below: true,
            kind: ComposeLayerKind::SolidFill {
                color_rgba: [0.0, 0.2, 1.0, 1.0],
            },
            ..Default::default()
        });

        let mut renderer = ComposeRenderer::new();
        let cpu_out = renderer.render_document(&doc, &base, w, h, None);

        // Corner pixel (4, 4) is OUTSIDE the ellipse -> MUST remain untouched RAW Base green!
        let corner_i = (4 * w + 4) as usize * 4;
        assert_eq!(
            &cpu_out.rgba8[corner_i..corner_i + 4],
            &[20, 120, 40, 255],
            "clipped layer must NOT bleed onto opaque RAW Base outside base layer alpha"
        );

        // Center pixel (32, 32) is INSIDE the ellipse -> MUST be clipped blue!
        let center_i = (32 * w + 32) as usize * 4;
        assert!(
            cpu_out.rgba8[center_i + 2] > 230 && cpu_out.rgba8[center_i] < 30,
            "clipped blue layer must paint inside ellipse center, got {:?}",
            &cpu_out.rgba8[center_i..center_i + 4]
        );

        // Also verify linked mask moves with layer transform (P0-9) and GPU ping-pong parity!
        let mut mask_left = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..(w / 2) {
                mask_left[(y * w + x) as usize] = 255;
            }
        }
        let mut mask_doc = ComposeDocument::default();
        mask_doc.layers.push(ComposeLayer {
            id: "shifted_masked".to_owned(),
            name: "Shifted Masked".to_owned(),
            transform: LayerTransform {
                offset_uv: [0.25, 0.0],
                ..Default::default()
            },
            mask: Some(ComposeLayerMask {
                width: w,
                height: h,
                inverted: false,
                feather_px: 0.0,
                alpha_r8: Arc::new(mask_left.clone()),
            }),
            mask_linked: true,
            kind: ComposeLayerKind::SolidFill {
                color_rgba: [1.0, 0.0, 0.0, 1.0],
            },
            ..Default::default()
        });
        let linked_out = renderer.render_document(&mask_doc, &base, w, h, None);
        // At u = 0.625 (x = 40), dst_u > 0.5 (unlinked mask would be 0),
        // but src_u = 0.625 - 0.25 = 0.375 < 0.5 -> linked mask is 255 -> red!
        let p_mid_right = (32 * w + 40) as usize * 4;
        assert!(
            linked_out.rgba8[p_mid_right] > 220,
            "linked mask must follow layer offset, got {:?}",
            &linked_out.rgba8[p_mid_right..p_mid_right + 4]
        );

        // Unlinked mask stays anchored to canvas left half (x = 40 stays RAW Base green).
        mask_doc.layers[1].mask_linked = false;
        let unlinked_out = renderer.render_document(&mask_doc, &base, w, h, None);
        assert_eq!(
            &unlinked_out.rgba8[p_mid_right..p_mid_right + 4],
            &[20, 120, 40, 255],
            "unlinked mask must remain anchored in canvas space"
        );

        // Verify GPU ping-pong multi-layer path matches CPU reference if an adapter is available.
        if let Ok(gpu) = HeadlessGpu::new() {
            let gpu_out =
                renderer.render_document(&doc, &base, w, h, Some((&gpu.device, &gpu.queue)));
            let max_diff = gpu_out
                .rgba8
                .iter()
                .zip(cpu_out.rgba8.iter())
                .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 2,
                "GPU ping-pong clipping group mismatch vs CPU: {max_diff}"
            );
            renderer.release_gpu();
            assert!(!renderer.is_gpu_initialized());
        }
    }

    #[test]
    fn compose_layer_effects_fill_opacity_and_blend_if_work_end_to_end() {
        use rawr_core::{
            ColorOverlayEffect, DropShadowEffect, InnerGlowEffect, OuterGlowEffect, StrokeEffect,
        };

        let (w, h) = (64u32, 64u32);
        // Horizontal luminance ramp background (black on left -> white on right).
        let mut bg = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = ((x as f32 / (w - 1) as f32) * 255.0).round() as u8;
                let p = (y * w + x) as usize * 4;
                bg[p] = v;
                bg[p + 1] = v;
                bg[p + 2] = v;
                bg[p + 3] = 255;
            }
        }

        // Centered solid white square [20..44) x [20..44) on transparent layer.
        let mut sq = vec![0u8; (w * h * 4) as usize];
        for y in 20..44 {
            for x in 20..44 {
                let p = (y * w + x) as usize * 4;
                sq[p..p + 4].copy_from_slice(&[240, 240, 240, 255]);
            }
        }

        // 1. Fill Opacity = 0.0 with DropShadow + OuterGlow + Stroke MUST keep effects visible
        //    while making the interior fill transparent!
        let effects = LayerEffects {
            drop_shadow: DropShadowEffect {
                enabled: true,
                color_rgba: [0.0, 0.0, 0.0, 1.0],
                offset_px: [5.0, 5.0],
                blur_px: 2.0,
                spread_px: 0.0,
                opacity: 0.9,
            },
            outer_glow: OuterGlowEffect {
                enabled: true,
                color_rgba: [1.0, 0.9, 0.0, 1.0],
                blur_px: 3.0,
                spread_px: 1.0,
                opacity: 0.8,
            },
            inner_glow: InnerGlowEffect::default(),
            stroke: StrokeEffect {
                enabled: true,
                color_rgba: [1.0, 0.0, 0.0, 1.0],
                width_px: 2.0,
                opacity: 1.0,
            },
            color_overlay: ColorOverlayEffect::default(),
        };
        let styled_zero_fill = apply_layer_effects(&sq, w, h, &effects, 0.0);
        // Just outside top edge (x = 32, y = 19): Stroke should be bright red & opaque!
        let stroke_px = (19 * w + 32) as usize * 4;
        assert!(
            styled_zero_fill[stroke_px] > 200 && styled_zero_fill[stroke_px + 3] > 200,
            "stroke must remain fully visible at fill_opacity=0.0, got {:?}",
            &styled_zero_fill[stroke_px..stroke_px + 4]
        );
        // Far center interior (x = 32, y = 32): interior body alpha is 0, only shifted shadow/glow behind!
        // Specifically with ColorOverlay + InnerGlow at fill_opacity = 1.0:
        let effects_inner = LayerEffects {
            inner_glow: InnerGlowEffect {
                enabled: true,
                color_rgba: [0.0, 1.0, 1.0, 1.0],
                blur_px: 3.0,
                opacity: 0.9,
            },
            color_overlay: ColorOverlayEffect {
                enabled: true,
                color_rgba: [0.0, 0.0, 1.0, 1.0],
                opacity: 1.0,
            },
            ..Default::default()
        };
        let styled_inner = apply_layer_effects(&sq, w, h, &effects_inner, 1.0);
        let center_p = (32 * w + 32) as usize * 4;
        assert!(
            styled_inner[center_p + 2] > 230 && styled_inner[center_p] < 20,
            "ColorOverlay should tint interior blue, got {:?}",
            &styled_inner[center_p..center_p + 4]
        );
        // Inner edge pixel (x = 20, y = 32) gets cyan InnerGlow (green channel lifted inside edge).
        let edge_p = (32 * w + 20) as usize * 4;
        assert!(
            styled_inner[edge_p + 1] > styled_inner[center_p + 1] + 20,
            "InnerGlow should illuminate inner boundary"
        );
        // Outside square (x = 5, y = 5) remains transparent.
        assert_eq!(styled_inner[(5 * w + 5) as usize * 4 + 3], 0);

        // 2. Blend-If underlying white ramp hides red overlay on bright right half of `bg`.
        let bif = BlendIfSettings {
            channel: BlendIfChannel::Gray,
            this_black: [0.0, 0.0],
            this_white: [1.0, 1.0],
            underlying_black: [0.0, 0.0],
            underlying_white: [0.4, 0.6],
        };
        let mut doc = ComposeDocument::default();
        doc.layers.push(ComposeLayer {
            id: "bif_red".to_owned(),
            name: "Shadow Red".to_owned(),
            blend_if: bif,
            kind: ComposeLayerKind::SolidFill {
                color_rgba: [1.0, 0.0, 0.0, 1.0],
            },
            ..Default::default()
        });
        let mut renderer = ComposeRenderer::new();
        let bif_cpu = renderer.render_document(&doc, &bg, w, h, None);
        // Left side (dark bg < 0.4): fully red!
        let left_p = (32 * w + 6) as usize * 4;
        assert!(bif_cpu.rgba8[left_p] > 240 && bif_cpu.rgba8[left_p + 1] < 15);
        // Right side (bright bg > 0.6): untouched bright gray bg!
        let right_p = (32 * w + 58) as usize * 4;
        assert_eq!(
            &bif_cpu.rgba8[right_p..right_p + 3],
            &bg[right_p..right_p + 3]
        );

        // Verify Blend-If GPU parity if adapter available.
        if let Ok(gpu) = HeadlessGpu::new() {
            let bif_gpu =
                renderer.render_document(&doc, &bg, w, h, Some((&gpu.device, &gpu.queue)));
            let max_diff = bif_gpu
                .rgba8
                .iter()
                .zip(bif_cpu.rgba8.iter())
                .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
                .max()
                .unwrap_or(0);
            assert!(max_diff <= 2, "GPU vs CPU Blend-If mismatch: {max_diff}");
            renderer.release_gpu();
        }

        // 3. Layer Groups: pass-through vs isolated vs hidden group visibility inheritance.
        let mut grp_doc = ComposeDocument::default();
        grp_doc.layers.push(ComposeLayer {
            id: "grp_1".to_owned(),
            name: "Adjustments".to_owned(),
            kind: ComposeLayerKind::Group {
                pass_through: true,
                expanded: true,
            },
            ..Default::default()
        });
        grp_doc.layers.push(ComposeLayer {
            id: "child_inv".to_owned(),
            name: "Child Invert".to_owned(),
            parent_group_id: Some("grp_1".to_owned()),
            kind: ComposeLayerKind::Adjustment(ComposeAdjustment::Invert),
            ..Default::default()
        });
        let pass_out = renderer.render_document(&grp_doc, &bg, w, h, None);
        // Pass-through group allows Invert adjustment to invert bg (left dark -> bright!).
        assert!(pass_out.rgba8[left_p] > 200);

        // Non-pass-through isolated group does NOT invert underlying bg (nothing inside group below Invert).
        grp_doc.layers[1].kind = ComposeLayerKind::Group {
            pass_through: false,
            expanded: true,
        };
        let iso_out = renderer.render_document(&grp_doc, &bg, w, h, None);
        assert_eq!(&iso_out.rgba8[left_p..left_p + 3], &bg[left_p..left_p + 3]);

        // Hidden group skips children completely.
        grp_doc.layers[1].kind = ComposeLayerKind::Group {
            pass_through: true,
            expanded: true,
        };
        grp_doc.layers[1].visible = false;
        let hidden_out = renderer.render_document(&grp_doc, &bg, w, h, None);
        assert_eq!(hidden_out.rgba8, bg);
    }

    #[test]
    fn compose_all_new_adjustments_frequency_separation_and_bucket_fill() {
        use rawr_core::GradientStop;

        let (w, h) = (48u32, 48u32);
        let mut img = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) as usize * 4;
                img[p] = ((x * 5) % 256) as u8;
                img[p + 1] = ((y * 5) % 256) as u8;
                img[p + 2] = (((x + y) * 3) % 256) as u8;
                img[p + 3] = 255;
            }
        }

        // Write a tiny valid 2x2x2 inverting .cube LUT file in temp dir for ColorLookup3D test.
        let lut_path =
            std::env::temp_dir().join(format!("rawr_compose_lut_test_{}.cube", std::process::id()));
        let cube_src = "\
TITLE \"InvertTest\"
LUT_3D_SIZE 2
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
";
        fs::write(&lut_path, cube_src).expect("write temp .cube LUT");

        let adjustments = vec![
            ComposeAdjustment::Curves {
                rgb: vec![[0.0, 0.0], [0.5, 0.72], [1.0, 1.0]],
                red: vec![[0.0, 0.0], [1.0, 0.9]],
                green: vec![],
                blue: vec![],
            },
            ComposeAdjustment::Exposure {
                exposure_ev: 0.75,
                offset: 0.02,
                gamma: 1.1,
            },
            ComposeAdjustment::Vibrance {
                vibrance: 0.65,
                saturation: 0.15,
            },
            ComposeAdjustment::GradientMap {
                stops: vec![
                    GradientStop {
                        pos: 1.0,
                        rgba: [1.0, 0.9, 0.3, 1.0],
                    },
                    GradientStop {
                        pos: 0.0,
                        rgba: [0.05, 0.1, 0.4, 1.0],
                    },
                ],
            },
            ComposeAdjustment::ColorLookup3D {
                lut_path: Some(lut_path.clone()),
                intensity: 0.8,
            },
            ComposeAdjustment::ChannelMixer {
                monochrome: true,
                red_out: [0.4, 0.4, 0.2],
                green_out: [0.0, 1.0, 0.0],
                blue_out: [0.0, 0.0, 1.0],
            },
            ComposeAdjustment::PhotoFilter {
                color_rgb: [1.0, 0.55, 0.1],
                density: 0.5,
                preserve_luminosity: true,
            },
            ComposeAdjustment::Threshold { level: 128 },
            ComposeAdjustment::Posterize { levels: 4 },
        ];

        for adj in &adjustments {
            let mut buf = img.clone();
            apply_compose_adjustment(&mut buf, w, h, adj);
            assert_ne!(buf, img, "adjustment {:?} should modify image", adj.label());
            // Alpha preserved everywhere.
            assert!(buf.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
        }

        // Verify Threshold produces strictly 0 or 255 RGB values.
        let mut thr_buf = img.clone();
        apply_compose_adjustment(
            &mut thr_buf,
            w,
            h,
            &ComposeAdjustment::Threshold { level: 120 },
        );
        assert!(
            thr_buf
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| (px[0] == 0 || px[0] == 255) && px[0] == px[1] && px[1] == px[2])
        );

        // Verify Posterize(4) produces only {0, 85, 170, 255}.
        let mut post_buf = img.clone();
        apply_compose_adjustment(
            &mut post_buf,
            w,
            h,
            &ComposeAdjustment::Posterize { levels: 4 },
        );
        assert!(
            post_buf
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| [0u8, 85, 170, 255].contains(&px[0]))
        );

        let _ = fs::remove_file(&lut_path);

        // Frequency Separation: Low + High (LinearLight) must mathematically reconstruct original!
        let (low_layer, high_layer) = build_frequency_separation_layers(&img, w, h, 3.0, false);
        assert_eq!(low_layer.blend_mode, BlendMode::Normal);
        assert_eq!(high_layer.blend_mode, BlendMode::LinearLight);
        let fs_doc = ComposeDocument {
            layers: vec![low_layer, high_layer],
            ..Default::default()
        };
        let mut renderer = ComposeRenderer::new();
        let recon = renderer.render_document(&fs_doc, &img, w, h, None);
        let max_recon_err = recon
            .rgba8
            .iter()
            .zip(img.iter())
            .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_recon_err <= 3,
            "Frequency Separation LinearLight reconstruction error too large: {max_recon_err}"
        );

        // Paint Bucket flood fill (contiguous + selection clipped).
        let mut bucket_img = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) as usize * 4;
                if x == 24 {
                    bucket_img[p..p + 4].copy_from_slice(&[0, 0, 0, 255]); // vertical barrier
                } else {
                    bucket_img[p..p + 4].copy_from_slice(&[200, 200, 200, 255]);
                }
            }
        }
        flood_fill_rgba8(
            &mut bucket_img,
            w,
            h,
            [0.2, 0.5],
            [255, 20, 40, 255],
            0.1,
            true,
            None,
        );
        assert_eq!(
            &bucket_img[(24 * w + 10) as usize * 4..(24 * w + 10) as usize * 4 + 4],
            &[255, 20, 40, 255]
        );
        assert_eq!(
            &bucket_img[(24 * w + 36) as usize * 4..(24 * w + 36) as usize * 4 + 4],
            &[200, 200, 200, 255],
            "contiguous flood fill must not cross barrier"
        );

        // BlurBrush, SharpenBrush, SmudgeBrush + selection clipping.
        let mut brush_img = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) as usize * 4;
                let v = if x < 24 { 240 } else { 20 };
                brush_img[p..p + 4].copy_from_slice(&[v, 100, 255 - v, 255]);
            }
        }
        let orig_brush = brush_img.clone();
        let brush_strokes = vec![
            RetouchStroke::new(
                10,
                RetouchStrokeKind::BlurBrush { strength: 0.9 },
                vec![[0.5, 0.25]],
                0.15,
                0.6,
            ),
            RetouchStroke::new(
                11,
                RetouchStrokeKind::SharpenBrush { strength: 0.9 },
                vec![[0.5, 0.5]],
                0.15,
                0.6,
            ),
            RetouchStroke::new(
                12,
                RetouchStrokeKind::SmudgeBrush { strength: 0.85 },
                vec![[0.35, 0.75], [0.65, 0.75]],
                0.12,
                0.5,
            ),
        ];
        apply_retouch_strokes_ex(&mut brush_img, w, h, &brush_strokes, None, None);
        assert_ne!(brush_img, orig_brush);
        // Smudge dragged bright white/red from left (x < 24) across boundary into dark right at y=36!
        assert!(
            brush_img[(36 * w + 26) as usize * 4] > orig_brush[(36 * w + 26) as usize * 4] + 30,
            "SmudgeBrush should carry bright left pixels rightward across seam"
        );

        // Canvas Crop & Straighten changes output dimensions cleanly.
        let crop_doc = ComposeDocument {
            canvas: CanvasCropSpec {
                crop_uv: Some([0.25, 0.25, 0.75, 0.75]),
                straighten_deg: 2.0,
                canvas_size_override: None,
                guides_h: vec![0.5],
                guides_v: vec![0.5],
                snap_to_guides: true,
            },
            ..Default::default()
        };
        let cropped = renderer.render_document(&crop_doc, &img, w, h, None);
        assert_eq!((cropped.width, cropped.height), (24, 24));
        assert_eq!(cropped.rgba8.len(), 24 * 24 * 4);
    }

    #[test]
    fn compose_unicode_ttf_text_bezier_path_and_marquee_color_range_refine() {
        use rawr_core::{BezierAnchor, VectorPath};

        let (w, h) = (160u32, 96u32);

        // 1. Real TTF/OTF Unicode typography (© é ü ñ — ™) + Bold / Italic / Mono / Serif
        let unicode_spec = TextLayerSpec {
            text: "Café ©2026\nÜber — Niño™".to_owned(),
            font_size_px: 22.0,
            color_rgba: [1.0, 1.0, 1.0, 1.0],
            align: TextAlign::Center,
            letter_spacing: 0.5,
            stroke_width_px: 1.0,
            stroke_color_rgba: [0.0, 0.0, 0.0, 1.0],
            shadow_offset_px: [2.0, 2.0],
            shadow_color_rgba: [0.0, 0.0, 0.0, 0.5],
            font_family: "Sans".to_owned(),
            bold: true,
            italic: true,
        };
        let text_rgba = render_text_layer(&unicode_spec, w, h);
        let opaque_count = text_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 180)
            .count();
        assert!(
            opaque_count > 300,
            "Unicode TTF text must render crisp filled glyphs, got only {opaque_count} opaque px"
        );
        // Verify Serif & Mono families also render cleanly.
        let mono_rgba = render_text_layer(
            &TextLayerSpec {
                text: "0123 ©".to_owned(),
                font_family: "Mono".to_owned(),
                font_size_px: 20.0,
                ..Default::default()
            },
            w,
            h,
        );
        assert!(mono_rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 200));

        // 2. Exact Rectangle full-bounds geometry (P0-10) & CustomPath cubic Bezier fill + stroke
        let full_rect = render_shape_layer(
            &VectorShapeKind::Rectangle {
                corner_radius_uv: 0.0,
            },
            [0.9, 0.3, 0.2, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            0.0,
            64,
            64,
        );
        // Pixel (1, 1) near border MUST be opaque (no 20% shrink!).
        assert!(
            full_rect[(64 + 1) * 4 + 3] > 200,
            "Rectangle must fill 100% of layer bounds (P0-10)"
        );

        let bezier = VectorPath {
            anchors: vec![
                BezierAnchor {
                    pos_uv: [0.2, 0.2],
                    in_handle_uv: [0.2, 0.2],
                    out_handle_uv: [0.5, 0.05],
                },
                BezierAnchor {
                    pos_uv: [0.8, 0.2],
                    in_handle_uv: [0.5, 0.05],
                    out_handle_uv: [0.9, 0.5],
                },
                BezierAnchor::corner([0.5, 0.85]),
            ],
            closed: true,
        };
        let path_rgba = render_shape_layer(
            &VectorShapeKind::CustomPath(bezier),
            [0.2, 0.8, 0.4, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            3.0,
            64,
            64,
        );
        // Interior center (32, 32) is filled green; far corner (2, 2) is transparent.
        assert!(path_rgba[(32 * 64 + 32) * 4 + 1] > 180);
        assert_eq!(path_rgba[(2 * 64 + 2) * 4 + 3], 0);

        // 3. Pro Selection Suite: rect marquee, ellipse marquee, color range, refine_edge,
        //    decontaminate_edges, transform.
        let rect_sel = SelectionState::from_rect_marquee(64, 64, [0.25, 0.25, 0.75, 0.75], 1.5);
        assert_eq!(rect_sel.alpha_r8[32 * 64 + 32], 255);
        assert_eq!(rect_sel.alpha_r8[2 * 64 + 2], 0);

        let mut ell_sel = SelectionState::from_ellipse_marquee(64, 64, [0.2, 0.2, 0.8, 0.8], 0.0);
        assert_eq!(ell_sel.alpha_r8[32 * 64 + 32], 255);
        assert_eq!(ell_sel.alpha_r8[14 * 64 + 14], 0);

        ell_sel.refine_edge(1.5, 2.0, 0.6, 2);
        assert!(ell_sel.alpha_r8[32 * 64 + 32] > 240);

        let moved_sel = ell_sel.transform(&LayerTransform {
            offset_uv: [0.25, 0.0],
            ..Default::default()
        });
        assert!(moved_sel.alpha_r8[32 * 64 + 48] > 200);
        assert!(moved_sel.alpha_r8[32 * 64 + 10] < 20);

        // Color Range + Decontaminate Edges on green-screen fringe cutout.
        let mut cutout = vec![0u8; 64 * 64 * 4];
        let mut mask = SelectionState::empty(64, 64);
        for y in 0..64usize {
            for x in 0..64usize {
                let p = (y * 64 + x) * 4;
                if x < 30 {
                    // Clean red foreground
                    cutout[p..p + 4].copy_from_slice(&[230, 30, 30, 255]);
                    mask.alpha_r8[y * 64 + x] = 255;
                } else if x == 30 {
                    // Semi-transparent fringe polluted by green spill
                    cutout[p..p + 4].copy_from_slice(&[90, 200, 60, 255]);
                    mask.alpha_r8[y * 64 + x] = 110;
                } else {
                    // Green screen background
                    cutout[p..p + 4].copy_from_slice(&[20, 220, 30, 255]);
                    mask.alpha_r8[y * 64 + x] = 0;
                }
            }
        }
        let color_sel = SelectionState::from_color_range(&cutout, 64, 64, [230, 30, 30], 0.25);
        assert_eq!(color_sel.alpha_r8[32 * 64 + 10], 255);
        assert_eq!(color_sel.alpha_r8[32 * 64 + 50], 0);

        let fringe_before_r = cutout[(32 * 64 + 30) * 4];
        let fringe_before_g = cutout[(32 * 64 + 30) * 4 + 1];
        SelectionState::decontaminate_edges(&mut cutout, 64, 64, &mask, 1.0);
        assert!(
            cutout[(32 * 64 + 30) * 4] > fringe_before_r + 30
                && cutout[(32 * 64 + 30) * 4 + 1] < fringe_before_g - 30,
            "decontaminate_edges should push red foreground onto green-spilled fringe"
        );

        // 4. PSD extraction emits clipping, fill_opacity, and Sky foreground harmonization layer!
        let mut psd_doc = ComposeDocument::default();
        psd_doc.layers.push(ComposeLayer {
            id: "sky_psd".to_owned(),
            name: "Sunset Sky".to_owned(),
            fill_opacity: 0.75,
            clip_to_below: false,
            kind: ComposeLayerKind::SkyReplacement(SkyReplacementSpec {
                builtin_sky: BuiltinSkyPreset::GoldenSunset,
                foreground_match: 0.65,
                ..Default::default()
            }),
            ..Default::default()
        });
        let mut renderer = ComposeRenderer::new();
        let (out_w, out_h, psd_layers, _) =
            renderer.render_layers_for_psd(&psd_doc, &cutout, 64, 64);
        assert_eq!((out_w, out_h), (64, 64));
        assert_eq!(
            psd_layers.len(),
            3,
            "SkyReplacement with foreground_match > 0.01 must emit extra clipped harmonization layer"
        );
        assert!(psd_layers[1].clipping);
        assert_eq!(psd_layers[1].blend_mode_key, BlendMode::Color.psd_key());
        assert_eq!(psd_layers[2].fill_opacity, f32_to_u8(0.75));
    }

    #[test]
    fn retouch_stroke_selection_mask_clips_on_raw_base_and_transformed_layers() {
        let (w, h) = (64u32, 64u32);
        // Uniform mid-gray opaque RAW Base.
        let mut base = vec![0u8; (w * h * 4) as usize];
        for px in base.as_chunks_mut::<4>().0 {
            *px = [100, 100, 100, 255];
        }

        // Canvas-space selection mask: only the right half (x >= 32) is selected.
        let mut right_half_mask = ComposeLayerMask::solid(w, h, 0);
        {
            let alpha = right_half_mask.alpha_mut();
            for y in 0..h as usize {
                for x in 32..w as usize {
                    alpha[y * w as usize + x] = 255;
                }
            }
        }
        right_half_mask.feather_px = 0.0;

        // 1. Paint stroke across the full horizontal center of RAW Base, clipped by right_half_mask.
        let mut raw_stroke = RetouchStroke::new(
            1,
            RetouchStrokeKind::Paint {
                color_rgba: [1.0, 0.0, 0.0, 1.0],
                opacity: 1.0,
            },
            vec![[0.15, 0.5], [0.85, 0.5]],
            0.12,
            1.0,
        );
        raw_stroke.selection_mask = Some(right_half_mask.clone());

        let mut doc = ComposeDocument::default();
        doc.retouch_strokes.push(raw_stroke);

        // Also verify scaled_for_resolution scales stroke.selection_mask.feather_px.
        let mut feather_doc = doc.clone();
        feather_doc.retouch_strokes[0]
            .selection_mask
            .as_mut()
            .unwrap()
            .feather_px = 3.0;
        let scaled_doc = feather_doc.scaled_for_resolution(2.0);
        assert!(
            (scaled_doc.retouch_strokes[0]
                .selection_mask
                .as_ref()
                .unwrap()
                .feather_px
                - 6.0)
                .abs()
                < 1e-4
        );

        let mut renderer = ComposeRenderer::new();
        let out = renderer.render_document(&doc, &base, w, h, None);
        // Inside selection (x=48, y=32): painted bright red.
        let p_in = (32 * w as usize + 48) * 4;
        assert!(
            out.rgba8[p_in] > 230 && out.rgba8[p_in + 1] < 20,
            "stroke inside selection_mask must paint red, got {:?}",
            &out.rgba8[p_in..p_in + 4]
        );
        // Outside selection (x=16, y=32): untouched mid-gray.
        let p_out = (32 * w as usize + 16) * 4;
        assert_eq!(
            &out.rgba8[p_out..p_out + 4],
            &[100, 100, 100, 255],
            "stroke outside selection_mask must be completely clipped"
        );

        // 2. Transformed PixelLayer (shifted +0.25 in X): canvas-space stroke & selection_mask
        //    must align in canvas coordinates!
        let mut xform_doc = ComposeDocument::default();
        xform_doc.layers.push(ComposeLayer {
            id: "shifted_px".to_owned(),
            name: "Shifted Paint".to_owned(),
            transform: LayerTransform {
                offset_uv: [0.25, 0.0],
                ..Default::default()
            },
            kind: ComposeLayerKind::PixelLayer {
                width: w,
                height: h,
                rgba8: Arc::new(vec![0u8; (w * h * 4) as usize]),
            },
            ..Default::default()
        });
        let mut layer_stroke = RetouchStroke::new(
            2,
            RetouchStrokeKind::Paint {
                color_rgba: [0.0, 0.0, 1.0, 1.0],
                opacity: 1.0,
            },
            vec![[0.35, 0.5], [0.80, 0.5]],
            0.10,
            1.0,
        );
        layer_stroke.target_layer_id = Some("shifted_px".to_owned());
        layer_stroke.selection_mask = Some(right_half_mask);
        xform_doc.retouch_strokes.push(layer_stroke);

        let out_xf = renderer.render_document(&xform_doc, &base, w, h, None);
        // Canvas x=48 (u=0.75, inside right-half selection & covered by shifted layer): blue!
        let xf_in = (32 * w as usize + 48) * 4;
        assert!(
            out_xf.rgba8[xf_in + 2] > 230 && out_xf.rgba8[xf_in] < 20,
            "transformed layer stroke inside canvas selection must be blue, got {:?}",
            &out_xf.rgba8[xf_in..xf_in + 4]
        );
        // Canvas x=24 (u=0.375, covered by stroke & shifted layer, but outside right-half selection):
        // must remain untouched RAW Base gray!
        let xf_out = (32 * w as usize + 24) * 4;
        assert_eq!(
            &out_xf.rgba8[xf_out..xf_out + 4],
            &[100, 100, 100, 255],
            "transformed layer stroke outside canvas selection must be clipped"
        );
    }

    #[test]
    fn heal_brush_and_clone_stamp_on_blank_pixel_layer_produce_opaque_halo_free_pixels() {
        let (w, h) = (64u32, 64u32);
        // Bright uniform warm-white source image [240, 220, 200, 255] with a dark blemish at (44, 32)
        // on the right half so we can verify both CloneStamp and HealBrush onto a blank PixelLayer.
        let mut bg = vec![0u8; (w * h * 4) as usize];
        for px in bg.as_chunks_mut::<4>().0 {
            *px = [240, 220, 200, 255];
        }

        // 1. Soft CloneStamp onto a completely blank transparent PixelLayer with sample_all_layers.
        let mut clone_layer = vec![0u8; (w * h * 4) as usize];
        let mut clone_stroke = RetouchStroke::new(
            10,
            RetouchStrokeKind::CloneStamp {
                source_uv: [0.25, 0.5],
                opacity: 1.0,
            },
            vec![[0.5, 0.5]],
            0.20,
            0.0, // fully soft brush edge to test halo-free straight-alpha compositing!
        );
        clone_stroke.sample_all_layers = true;
        apply_retouch_strokes_ex(&mut clone_layer, w, h, &[clone_stroke], Some(&bg), None);

        let center = (32 * w as usize + 32) * 4;
        assert!(
            clone_layer[center + 3] > 240,
            "CloneStamp center on blank layer must be opaque, got alpha {}",
            clone_layer[center + 3]
        );
        // Check a soft-edge pixel where alpha is partial (e.g. 20..200): its straight RGB MUST
        // stay ~[240, 220, 200] with ZERO dark halo!
        let mut checked_soft_edge = false;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let p = (y * w as usize + x) * 4;
                let a = clone_layer[p + 3];
                if (20..=200).contains(&a) {
                    checked_soft_edge = true;
                    assert!(
                        clone_layer[p] >= 235
                            && clone_layer[p + 1] >= 215
                            && clone_layer[p + 2] >= 195,
                        "CloneStamp soft edge at ({x},{y}) a={a} must be halo-free ~[240,220,200], got {:?}",
                        &clone_layer[p..p + 4]
                    );
                }
            }
        }
        assert!(
            checked_soft_edge,
            "expected partial-alpha soft brush edge pixels on CloneStamp"
        );

        // 2. HealBrush onto a completely blank transparent PixelLayer with sample_all_layers.
        let mut heal_layer = vec![0u8; (w * h * 4) as usize];
        let mut heal_stroke = RetouchStroke::new(
            11,
            RetouchStrokeKind::HealBrush {
                source_uv: [0.25, 0.5],
                opacity: 1.0,
            },
            vec![[0.65, 0.5]],
            0.16,
            0.0, // soft edge
        );
        heal_stroke.sample_all_layers = true;
        apply_retouch_strokes_ex(&mut heal_layer, w, h, &[heal_stroke], Some(&bg), None);

        let heal_center = (32 * w as usize + 42) * 4;
        assert!(
            heal_layer[heal_center + 3] > 230,
            "HealBrush center on blank PixelLayer must write opaque alpha, got {}",
            heal_layer[heal_center + 3]
        );
        assert!(
            heal_layer[heal_center] >= 230
                && heal_layer[heal_center + 1] >= 210
                && heal_layer[heal_center + 2] >= 190,
            "HealBrush on blank PixelLayer must match underlying lighting ~[240,220,200], got {:?}",
            &heal_layer[heal_center..heal_center + 4]
        );
        // Soft edge of HealBrush must also be halo-free!
        let mut checked_heal_edge = false;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let p = (y * w as usize + x) * 4;
                let a = heal_layer[p + 3];
                if (20..=200).contains(&a) {
                    checked_heal_edge = true;
                    assert!(
                        heal_layer[p] >= 230
                            && heal_layer[p + 1] >= 210
                            && heal_layer[p + 2] >= 190,
                        "HealBrush soft edge at ({x},{y}) a={a} must be halo-free, got {:?}",
                        &heal_layer[p..p + 4]
                    );
                }
            }
        }
        assert!(
            checked_heal_edge,
            "expected partial-alpha soft brush edge pixels on HealBrush"
        );
    }

    #[test]
    fn cropped_uv_roundtrip_and_psd_layers_respect_canvas_crop_and_group_z_order() {
        let (w, h) = (80u32, 60u32);
        let canvas = CanvasCropSpec {
            crop_uv: Some([0.2, 0.15, 0.8, 0.85]),
            straighten_deg: 12.5,
            canvas_size_override: None,
            ..Default::default()
        };

        // 1. Exact UV round-trip for cropped_uv_to_base_uv <-> base_uv_to_cropped_uv.
        for &[cu, cv] in &[[0.0, 0.0], [0.25, 0.75], [0.5, 0.5], [0.9, 0.1]] {
            let base_uv = cropped_uv_to_base_uv([cu, cv], w, h, &canvas);
            let back_uv = base_uv_to_cropped_uv(base_uv, w, h, &canvas);
            assert!(
                (back_uv[0] - cu).abs() < 1e-5 && (back_uv[1] - cv).abs() < 1e-5,
                "UV roundtrip mismatch for [{cu},{cv}]: base={base_uv:?}, back={back_uv:?}"
            );
        }
        // Identity canvas returns UV unchanged.
        let ident = CanvasCropSpec::default();
        assert_eq!(cropped_uv_to_base_uv([0.3, 0.7], w, h, &ident), [0.3, 0.7]);
        assert_eq!(base_uv_to_cropped_uv([0.3, 0.7], w, h, &ident), [0.3, 0.7]);

        // 2. Build a document where a Group sits BELOW a top-level Red layer, but the Group's
        //    Green child is appended AFTER the Red layer in `doc.layers`!
        //    True tree z-order (bottom-to-top) MUST be: RAW Base -> Green Child -> Top Red!
        let mut base = vec![0u8; (w * h * 4) as usize];
        for px in base.as_chunks_mut::<4>().0 {
            *px = [30, 30, 30, 255];
        }
        let mut doc = ComposeDocument {
            canvas: CanvasCropSpec {
                crop_uv: Some([0.25, 0.25, 0.75, 0.75]),
                straighten_deg: 0.0,
                canvas_size_override: None,
                ..Default::default()
            },
            ..Default::default()
        };
        doc.layers.push(ComposeLayer {
            id: "grp_bottom".to_owned(),
            name: "Bottom Group".to_owned(),
            kind: ComposeLayerKind::Group {
                pass_through: true,
                expanded: true,
            },
            ..Default::default()
        });
        doc.layers.push(ComposeLayer {
            id: "top_red".to_owned(),
            name: "Top Red".to_owned(),
            mask: Some(ComposeLayerMask::solid(w, h, 200)),
            kind: ComposeLayerKind::SolidFill {
                color_rgba: [1.0, 0.0, 0.0, 1.0],
            },
            ..Default::default()
        });
        doc.layers.push(ComposeLayer {
            id: "child_green".to_owned(),
            name: "Group Green Child".to_owned(),
            parent_group_id: Some("grp_bottom".to_owned()),
            kind: ComposeLayerKind::SolidFill {
                color_rgba: [0.0, 1.0, 0.0, 1.0],
            },
            ..Default::default()
        });

        // Verify shared tree order: [0 (RAW Base), 3 (Green Child), 1 (Bottom Group), 2 (Top Red)].
        let tree_order = compose_layer_tree_order_bottom_to_top(&doc.layers);
        assert_eq!(tree_order, vec![0, 3, 1, 2]);

        let mut renderer = ComposeRenderer::new();
        let uncropped = renderer.render_document_uncropped(&doc, &base, w, h, None);
        assert_eq!((uncropped.width, uncropped.height), (w, h));

        let cropped = renderer.render_document(&doc, &base, w, h, None);
        let (psd_w, psd_h, psd_layers, merged_rgb8) =
            renderer.render_layers_for_psd(&doc, &base, w, h);

        assert_eq!((psd_w, psd_h), (40, 30));
        assert_eq!((psd_w, psd_h), (cropped.width, cropped.height));
        assert_eq!(merged_rgb8.len(), (psd_w * psd_h * 3) as usize);
        assert_eq!(psd_layers.len(), 3);
        assert_eq!(psd_layers[0].name, "RAW Base");
        assert_eq!(
            psd_layers[1].name, "Group Green Child",
            "Group child must precede Top Red in PSD z-order (P1-1)"
        );
        assert_eq!(psd_layers[2].name, "Top Red");

        for l in &psd_layers {
            assert_eq!(
                l.rgba8.len(),
                (psd_w * psd_h * 4) as usize,
                "PSD layer '{}' must be cropped to {}x{}",
                l.name,
                psd_w,
                psd_h
            );
            if let Some(m) = l.mask_r8.as_ref() {
                assert_eq!(
                    m.len(),
                    (psd_w * psd_h) as usize,
                    "PSD layer '{}' mask must be cropped to {}x{}",
                    l.name,
                    psd_w,
                    psd_h
                );
            }
        }
    }

    #[test]
    fn pass_through_group_with_opacity_and_mask_applies_inner_adjustment_layers() {
        let (w, h) = (64u32, 64u32);
        // Uniform dark gray RAW Base [60, 60, 60, 255]. Invert turns it into [195, 195, 195, 255].
        let mut base = vec![0u8; (w * h * 4) as usize];
        for px in base.as_chunks_mut::<4>().0 {
            *px = [60, 60, 60, 255];
        }

        // Mask revealing only the left half (x < 32).
        let mut left_mask = ComposeLayerMask::solid(w, h, 0);
        {
            let alpha = left_mask.alpha_mut();
            for y in 0..h as usize {
                for x in 0..32usize {
                    alpha[y * w as usize + x] = 255;
                }
            }
        }

        let mut doc = ComposeDocument::default();
        doc.layers.push(ComposeLayer {
            id: "pt_grp".to_owned(),
            name: "Pass-Through Adj Group".to_owned(),
            opacity: 0.5,
            mask: Some(left_mask),
            kind: ComposeLayerKind::Group {
                pass_through: true,
                expanded: true,
            },
            ..Default::default()
        });
        doc.layers.push(ComposeLayer {
            id: "inner_invert".to_owned(),
            name: "Inner Invert".to_owned(),
            parent_group_id: Some("pt_grp".to_owned()),
            kind: ComposeLayerKind::Adjustment(ComposeAdjustment::Invert),
            ..Default::default()
        });

        let mut renderer = ComposeRenderer::new();
        let out = renderer.render_document(&doc, &base, w, h, None);

        // Left half (revealed by mask, 50% opacity): lerp(60, 195, 0.5) = 127..128!
        let p_left = (32 * w as usize + 16) * 4;
        assert!(
            (124..=131).contains(&out.rgba8[p_left]),
            "Pass-Through group at 50% opacity must apply inner Invert (~128), got {:?}",
            &out.rgba8[p_left..p_left + 4]
        );
        // Right half (masked out): untouched [60, 60, 60, 255]!
        let p_right = (32 * w as usize + 48) * 4;
        assert_eq!(
            &out.rgba8[p_right..p_right + 4],
            &[60, 60, 60, 255],
            "Pass-Through group masked-out half must remain untouched"
        );
    }

    #[test]
    fn compose_renderer_layer_cache_reuses_unchanged_layers_and_blur_matches_exact() {
        let (w, h) = (96u32, 80u32);
        let mut base = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let p = (y * w as usize + x) * 4;
                base[p] = ((x * 2) % 256) as u8;
                base[p + 1] = ((y * 3) % 256) as u8;
                base[p + 2] = 120;
                base[p + 3] = 255;
            }
        }

        // Feathered half-canvas mask to verify feathered mask caching.
        let mut half_mask = ComposeLayerMask::solid(w, h, 0);
        {
            let alpha = half_mask.alpha_mut();
            for y in 0..h as usize {
                for x in 0..(w as usize / 2) {
                    alpha[y * w as usize + x] = 255;
                }
            }
        }
        half_mask.feather_px = 4.0;

        let mut doc = ComposeDocument::default();
        doc.layers.push(ComposeLayer {
            id: "blurred_shape".to_owned(),
            name: "Blurred Shape".to_owned(),
            opacity: 0.9,
            mask: Some(half_mask),
            filters: vec![SmartFilter::GaussianBlur { radius_px: 3.0 }],
            kind: ComposeLayerKind::Shape {
                kind: VectorShapeKind::Ellipse,
                fill_rgba: [0.95, 0.25, 0.2, 1.0],
                stroke_rgba: [1.0, 1.0, 1.0, 1.0],
                stroke_width_px: 2.0,
            },
            ..Default::default()
        });
        doc.layers.push(ComposeLayer {
            id: "top_solid".to_owned(),
            name: "Top Solid".to_owned(),
            opacity: 0.25,
            kind: ComposeLayerKind::SolidFill {
                color_rgba: [0.1, 0.4, 0.9, 1.0],
            },
            ..Default::default()
        });

        let mut renderer = ComposeRenderer::new();
        assert_eq!(renderer.layer_cache_hits(), 0);
        assert_eq!(renderer.mask_cache_hits(), 0);

        // 1. First render populates per-layer raster cache + feathered mask cache.
        let out_first = renderer.render_document(&doc, &base, w, h, None);
        assert_eq!(out_first.merged_rgb8.len(), (w * h * 3) as usize);
        assert_eq!(renderer.layer_cache_hits(), 0);
        assert_eq!(renderer.mask_cache_hits(), 0);

        // 2. Render via `render_document_rgba8` with ONLY `top_solid.opacity` tweaked:
        //    both `blurred_shape` AND `top_solid` (content unchanged, only opacity changed!)
        //    AND the feathered mask MUST hit cache, while `merged_rgb8` is skipped!
        doc.layers[2].opacity = 0.65;
        let out_rgba_only = renderer.render_document_rgba8(&doc, &base, w, h, None);
        assert!(
            out_rgba_only.merged_rgb8.is_empty(),
            "render_document_rgba8 must skip allocating merged_rgb8"
        );
        assert!(
            renderer.layer_cache_hits() >= 2,
            "expected >= 2 layer cache hits on unchanged layers, got {}",
            renderer.layer_cache_hits()
        );
        assert!(
            renderer.mask_cache_hits() >= 1,
            "expected >= 1 feathered mask cache hit, got {}",
            renderer.mask_cache_hits()
        );
        assert_ne!(
            out_rgba_only.rgba8, out_first.rgba8,
            "tweaking top_solid opacity must still update composited output"
        );

        // Full `render_document` at the same state must match `render_document_rgba8` bit-for-bit.
        let out_full_same = renderer.render_document(&doc, &base, w, h, None);
        assert_eq!(out_full_same.rgba8, out_rgba_only.rgba8);
        assert_eq!(out_full_same.merged_rgb8.len(), (w * h * 3) as usize);

        // 3. Mutating a layer's content (`fill_rgba`) and mutating its feathered mask via
        //    `alpha_mut()` MUST cleanly invalidate their respective caches!
        let hits_before_edit = renderer.layer_cache_hits();
        let mask_hits_before_edit = renderer.mask_cache_hits();
        doc.layers[1].kind = ComposeLayerKind::Shape {
            kind: VectorShapeKind::Ellipse,
            fill_rgba: [0.1, 0.95, 0.2, 1.0],
            stroke_rgba: [1.0, 1.0, 1.0, 1.0],
            stroke_width_px: 2.0,
        };
        if let Some(m) = doc.layers[1].mask.as_mut() {
            m.alpha_mut().fill(255);
        }
        let out_edited = renderer.render_document_rgba8(&doc, &base, w, h, None);
        assert_ne!(
            out_edited.rgba8, out_rgba_only.rgba8,
            "mutating cached layer shape and mask must invalidate cache and re-render"
        );
        // `top_solid` still hit cache (+1), while `blurred_shape` and its mask missed!
        assert_eq!(renderer.layer_cache_hits(), hits_before_edit + 1);
        assert_eq!(renderer.mask_cache_hits(), mask_hits_before_edit);

        // 4. Verify in-place ping-pong `gaussian_blur_rgba_f32` invariants:
        //    (a) Uniform field is preserved exactly (zero boundary bias).
        let (bw, bh) = (73usize, 145usize); // deliberately non-multiple of 64 to exercise partial tiles + multiple bands!
        let mut uniform = vec![0u8; bw * bh * 4];
        for px in uniform.as_chunks_mut::<4>().0 {
            *px = [102, 153, 204, 255];
        }
        let blurred_uniform = gaussian_blur_rgba_f32(&uniform, bw, bh, 6.5, false);
        for px in &blurred_uniform {
            assert!((px[0] - 102.0 / 255.0).abs() < 1e-4);
            assert!((px[1] - 153.0 / 255.0).abs() < 1e-4);
            assert!((px[2] - 204.0 / 255.0).abs() < 1e-4);
            assert!((px[3] - 1.0).abs() < 1e-4);
        }

        //    (b) Centered impulse preserves total mass and 4-way mirror symmetry.
        let mut impulse = vec![0u8; bw * bh * 4];
        let cx = bw / 2;
        let cy = bh / 2;
        let c_idx = (cy * bw + cx) * 4;
        impulse[c_idx..c_idx + 4].copy_from_slice(&[255, 255, 255, 255]);
        let blurred_imp = gaussian_blur_rgba_f32(&impulse, bw, bh, 4.0, false);
        let mass: f64 = blurred_imp.iter().map(|p| f64::from(p[0])).sum();
        assert!(
            (mass - 1.0).abs() < 1e-3,
            "in-place Gaussian blur must conserve impulse mass (~1.0), got {mass}"
        );
        let center_val = blurred_imp[cy * bw + cx][0];
        assert!(center_val > 0.0 && center_val < 0.2);
        for d in 1..=8 {
            let left = blurred_imp[cy * bw + (cx - d)][0];
            let right = blurred_imp[cy * bw + (cx + d)][0];
            let up = blurred_imp[(cy - d) * bw + cx][0];
            let down = blurred_imp[(cy + d) * bw + cx][0];
            assert!(
                (left - right).abs() < 1e-5 && (up - down).abs() < 1e-5,
                "impulse blur must be symmetric at offset {d}: L={left} R={right} U={up} D={down}"
            );
            assert!(
                (left - up).abs() < 1e-5,
                "isotropic impulse blur must match horizontally & vertically at offset {d}: H={left} V={up}"
            );
        }

        //    (c) Direct exact match against naive reference 1D-separable box blur passes.
        let mut pattern = vec![0u8; bw * bh * 4];
        for y in 0..bh {
            for x in 0..bw {
                let p = (y * bw + x) * 4;
                pattern[p] = ((x * 13 + y * 7) % 256) as u8;
                pattern[p + 1] = ((x * 5 + y * 19) % 256) as u8;
                pattern[p + 2] = ((x * 23 + y * 3) % 256) as u8;
                pattern[p + 3] = 255;
            }
        }
        let sigma = 5.0f32;
        let fast_blurred = gaussian_blur_rgba_f32(&pattern, bw, bh, sigma, false);
        let boxes = boxes_for_gauss(sigma, 3);
        let mut ref_buf: Vec<[f32; 4]> = pattern
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| {
                [
                    f32::from(p[0]) / 255.0,
                    f32::from(p[1]) / 255.0,
                    f32::from(p[2]) / 255.0,
                    f32::from(p[3]) / 255.0,
                ]
            })
            .collect();
        for b_sz in boxes {
            let r = (b_sz - 1) / 2;
            if r == 0 {
                continue;
            }
            let denom = (2 * r + 1) as f32;
            let mut h_out = vec![[0.0f32; 4]; bw * bh];
            for y in 0..bh {
                for x in 0..bw {
                    let mut sum = [0.0f32; 4];
                    for dx in -(r as isize)..=(r as isize) {
                        let sx = (x as isize + dx).clamp(0, bw as isize - 1) as usize;
                        let px = ref_buf[y * bw + sx];
                        for c in 0..4 {
                            sum[c] += px[c];
                        }
                    }
                    h_out[y * bw + x] = [
                        sum[0] / denom,
                        sum[1] / denom,
                        sum[2] / denom,
                        sum[3] / denom,
                    ];
                }
            }
            let mut v_out = vec![[0.0f32; 4]; bw * bh];
            for y in 0..bh {
                for x in 0..bw {
                    let mut sum = [0.0f32; 4];
                    for dy in -(r as isize)..=(r as isize) {
                        let sy = (y as isize + dy).clamp(0, bh as isize - 1) as usize;
                        let px = h_out[sy * bw + x];
                        for c in 0..4 {
                            sum[c] += px[c];
                        }
                    }
                    v_out[y * bw + x] = [
                        sum[0] / denom,
                        sum[1] / denom,
                        sum[2] / denom,
                        sum[3] / denom,
                    ];
                }
            }
            ref_buf = v_out;
        }
        let max_blur_err = fast_blurred
            .iter()
            .zip(ref_buf.iter())
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(
            max_blur_err < 1e-4,
            "in-place ping-pong Gaussian blur must match naive reference exactly, max_err={max_blur_err}"
        );

        // 5. Verify `clear_image_cache()` clears per-layer caches cleanly.
        renderer.clear_image_cache();
        let hits_after_clear = renderer.layer_cache_hits();
        let _ = renderer.render_document_rgba8(&doc, &base, w, h, None);
        assert_eq!(
            renderer.layer_cache_hits(),
            hits_after_clear,
            "clear_image_cache must flush per-layer raster cache"
        );

        // 6. Verify `bump_base_revision()` invalidates SmartRawBase cache on in-place edits
        //    and turning off feathering evicts old feathered mask cache entries immediately.
        let mut rev_doc = ComposeDocument::default();
        rev_doc.layers[0]
            .filters
            .push(SmartFilter::GaussianBlur { radius_px: 1.5 });
        let mut rev_base = vec![90u8; (w * h * 4) as usize];
        for px in rev_base.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        let mut rev_renderer = ComposeRenderer::new();
        let _ = rev_renderer.render_document_rgba8(&rev_doc, &rev_base, w, h, None);
        let hits_before = rev_renderer.layer_cache_hits();
        let _ = rev_renderer.render_document_rgba8(&rev_doc, &rev_base, w, h, None);
        assert!(
            rev_renderer.layer_cache_hits() > hits_before,
            "unchanged SmartRawBase must hit layer cache"
        );
        let hits_after_hit = rev_renderer.layer_cache_hits();
        rev_renderer.bump_base_revision();
        let _ = rev_renderer.render_document_rgba8(&rev_doc, &rev_base, w, h, None);
        assert_eq!(
            rev_renderer.layer_cache_hits(),
            hits_after_hit,
            "bump_base_revision must invalidate SmartRawBase cache even when bytes unchanged"
        );

        // Mask cache eviction when feather_px drops <= 0.25
        let mut mask = ComposeLayerMask::new(w, h, vec![255u8; (w * h) as usize]);
        mask.feather_px = 4.0;
        let _ = rev_renderer.prepare_layer_mask_cached("m_layer", Some(&mask));
        assert_eq!(rev_renderer.mask_cache.len(), 1);
        mask.feather_px = 0.0;
        let _ = rev_renderer.prepare_layer_mask_cached("m_layer", Some(&mask));
        assert!(
            rev_renderer.mask_cache.is_empty(),
            "feather_px <= 0.25 must evict stale feathered mask cache entry immediately"
        );
    }

    #[test]
    fn compose_gpu_blender_rejects_oversized_dimensions_without_panic() {
        let Ok(gpu) = crate::HeadlessGpu::new() else {
            eprintln!("Skipping GPU dimension guard test: no adapter available");
            return;
        };
        let max_dim = gpu.device.limits().max_texture_dimension_2d;
        assert!(ComposeGpuBlender::can_handle_dimensions(
            &gpu.device,
            64,
            64
        ));
        assert!(
            !ComposeGpuBlender::can_handle_dimensions(&gpu.device, max_dim.saturating_add(1), 64),
            "width exceeding max_texture_dimension_2d must return false"
        );
        assert!(
            !ComposeGpuBlender::can_handle_dimensions(&gpu.device, 64, max_dim.saturating_add(1)),
            "height exceeding max_texture_dimension_2d must return false"
        );
        let mut blender = ComposeGpuBlender::new();
        let res =
            blender.upload_canvas_gpu(&gpu.device, &gpu.queue, &[], max_dim.saturating_add(1), 64);
        assert!(
            res.is_err(),
            "upload_canvas_gpu must return Err cleanly for oversized dimensions"
        );
    }
}
