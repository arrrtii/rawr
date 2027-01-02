use crate::RawrGpuPipeline;
use egui_wgpu::wgpu;
use rawr_color::{Lut3D, Mat3, SoftProofLut};
use tracing::warn;

impl RawrGpuPipeline {
    /// The view retains the texture. A lighting drag only changes uniforms.
    pub(crate) fn update_relight_depth(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: Option<&rawr_core::Relighting>,
    ) {
        let Some(scene) = scene else {
            if self.uploaded_relight_depth.take().is_some() {
                self.relight_depth_view = self.lens_blur_depth_view.clone();
                self.rebuild_develop_bind_group(device);
            }
            return;
        };
        let depth = &scene.depth;
        if self
            .uploaded_relight_depth
            .as_ref()
            .is_some_and(|prev| prev.shares_storage(depth))
        {
            return;
        }
        let [w, h] = depth.size();
        let tex = Self::create_depth_r8_texture(device, "rawr_relight_depth", w, h);
        Self::write_depth_r8_data(queue, &tex, w, h, depth.pixels());
        self.relight_depth_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.uploaded_relight_depth = Some(depth.clone());
        self.rebuild_develop_bind_group(device);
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

    pub(crate) fn ensure_lut3d_initialized(&mut self, queue: &wgpu::Queue) {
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

    pub(crate) fn create_ai_masks_texture(
        device: &wgpu::Device,
        size: wgpu::Extent3d,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rawr_ai_masks_tex"),
            size,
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

    pub(crate) fn create_depth_r8_texture(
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

    pub(crate) fn rebuild_develop_bind_group(&mut self, device: &wgpu::Device) {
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
                &loaded.color_anchor_buf,
                &loaded.mask_adjs_buf,
                &loaded.sub_masks_buf,
                &loaded.after_view,
                &self.ai_masks_view,
                &self.strands.view,
                &self.lens_blur_depth_view,
                &self.relight_depth_view,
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

    pub(crate) fn create_lut3d_texture(
        device: &wgpu::Device,
        label: &str,
        size: u32,
    ) -> wgpu::Texture {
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
}
