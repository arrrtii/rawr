use super::BlendLayerOptions;
use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;
use rawr_core::{BlendIfChannel, BlendIfSettings, BlendMode, LayerTransform};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Embedded WGSL compute shader for 16-blend-mode GPU layer compositing.
pub const EMBEDDED_COMPOSE_WGSL: &str = include_str!("../../../../shaders/compose.wgsl");

const GPU_TEX_POOL_MAX: usize = 4;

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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct ComposeUniformParams {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) src_width: u32,
    pub(super) src_height: u32,

    pub(super) mask_width: u32,
    pub(super) mask_height: u32,
    pub(super) blend_mode: u32,
    pub(super) flags: u32,

    pub(super) opacity: f32,
    pub(super) fill_opacity: f32,
    pub(super) offset_x: f32,
    pub(super) offset_y: f32,

    pub(super) scale_x: f32,
    pub(super) scale_y: f32,
    pub(super) rotation_rad: f32,
    pub(super) skew_x: f32,

    pub(super) skew_y: f32,
    pub(super) blend_if_channel: u32,
    pub(super) _pad0: f32,
    pub(super) _pad1: f32,

    pub(super) this_black: [f32; 2],
    pub(super) this_white: [f32; 2],

    pub(super) under_black: [f32; 2],
    pub(super) under_white: [f32; 2],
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
