use crate::uniforms::ViewportUniforms;
use crate::{CompareMode, RawrGpuPipeline};
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor, wgpu};

impl RawrGpuPipeline {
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

    pub(crate) fn rebuild_viewport_bind_group(&mut self, device: &wgpu::Device) {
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
