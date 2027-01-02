//! Image-space strand coverage cached independently of interactive adjustments.
//! One R8 layer per Subject/Background component, shared by preview and export.
use crate::uniforms::SubMaskGpu;
use crate::{GpuError, RawrGpuPipeline};
use egui_wgpu::wgpu::{self, util::DeviceExt};

pub(super) const SHADER: &str = include_str!("../../../shaders/strands.wgsl");

pub(super) struct StrandCache {
    pub view: wgpu::TextureView,
    texture: wgpu::Texture,
    layers: Vec<[u32; 2]>,
    pipeline: Option<wgpu::RenderPipeline>,
    dirty: bool,
    #[cfg(test)]
    pub draws: usize,
}

impl StrandCache {
    pub fn new(device: &wgpu::Device) -> Self {
        let (texture, view) = allocate(device, 1, 1, 1);
        Self {
            texture,
            view,
            pipeline: None,
            layers: Vec::new(),
            dirty: false,
            #[cfg(test)]
            draws: 0,
        }
    }

    pub fn reload(&mut self, pipeline: wgpu::RenderPipeline) {
        self.pipeline = Some(pipeline);
        self.dirty = true;
    }

    /// The input key ignores brush hints, edge settings and local adjustments.
    /// These are all applied downstream of the cached evidence.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        size: [u32; 2],
        masks: &mut [SubMaskGpu],
        changed: bool,
    ) -> bool {
        let mut count = 0;
        for sm in masks {
            if sm.header[0] != 5 || sm.header[3] & 8 == 0 {
                continue;
            }
            // Only the raster layer and Subject/Background flag determine
            // the seed. Inversion is applied later when combining masks.
            let key = [sm.header[2], sm.header[3] & ((15 << 8) | 32)];
            if self.layers.get(count) != Some(&key) {
                self.layers.truncate(count);
                self.layers.push(key);
                self.dirty = true;
            }
            sm.header[3] |= (count as u32) << 16;
            count += 1;
        }
        self.layers.truncate(count);
        let [w, h] = if count == 0 {
            [1, 1]
        } else {
            working_size(size, device.limits().max_texture_dimension_2d)
        };
        let depth = (count as u32).max(1);
        let resize = self.texture.width() != w
            || self.texture.height() != h
            || self.texture.depth_or_array_layers() != depth;
        if resize {
            (self.texture, self.view) = allocate(device, w, h, depth);
        }
        self.dirty = count > 0 && (self.dirty || changed || resize);
        resize
    }

    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pre: &wgpu::TextureView,
        masks: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) {
        if !self.dirty {
            return;
        }
        let pipeline = self
            .pipeline
            .get_or_insert_with(|| build_pipeline(device, SHADER));
        for (index, &[size, flags]) in self.layers.iter().enumerate() {
            let params = [self.texture.width(), self.texture.height(), size, flags];
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rawr_strand_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rawr_strand_bindings"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(pre),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(masks),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            });
            let view = self.texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: index as u32,
                array_layer_count: Some(1),
                ..Default::default()
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rawr_trace_strands"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.draw(0..3, 0..1);
            #[cfg(test)]
            {
                self.draws += 1;
            }
        }
        self.dirty = false;
    }
}

fn working_size([w, h]: [u32; 2], max_texture_dim: u32) -> [u32; 2] {
    let limit = rawr_core::MAX_MATTE_DIM.min(max_texture_dim.max(1));
    let scale = (f64::from(limit) / f64::from(w.max(h))).min(1.0);
    [w, h].map(|v| ((f64::from(v) * scale).round() as u32).clamp(1, limit))
}

fn allocate(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    depth_or_array_layers: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rawr_strand_coverage"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (texture, view)
}

pub(super) fn build_pipeline(device: &wgpu::Device, src: &str) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rawr_strands"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("rawr_strands"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::RED,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl RawrGpuPipeline {
    /// Blocking readback only for the dedicated matting worker. Its private
    /// renderer has exactly one subject component at the same working size.
    pub fn readback_matting_strands(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<u8>, GpuError> {
        let tex = &self.strands.texture;
        if self.strands.layers.len() != 1 || self.strands.dirty {
            return Err(GpuError::ReadbackFailed);
        }
        let pitch = tex
            .width()
            .next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_strand_readback"),
            size: u64::from(pitch) * u64::from(tex.height()),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: Some(tex.height()),
                },
            },
            tex.size(),
        );
        queue.submit(Some(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|_| GpuError::ReadbackFailed)?;
        if !matches!(rx.try_recv(), Ok(Ok(()))) {
            return Err(GpuError::ReadbackFailed);
        }
        let mapped = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|_| GpuError::ReadbackFailed)?;
        let mut pixels = Vec::with_capacity((tex.width() * tex.height()) as usize);
        for row in mapped.chunks_exact(pitch as usize) {
            pixels.extend_from_slice(&row[..tex.width() as usize]);
        }
        drop(mapped);
        staging.unmap();
        Ok(pixels)
    }
}
