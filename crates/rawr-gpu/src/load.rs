use crate::uniforms::{
    DemosaicUniforms, DevelopUniforms, DownsampleUniforms, HistUniforms, MaskAdjustGpu,
    OpticsDenoiseUniforms, PyramidUniforms, SpotGpu, SubMaskGpu,
};
use crate::{
    AUTO_PROXY_MAX_DIM, CachedRawSource, INITIAL_SPOTS_CAPACITY, INITIAL_SUBMASK_CAPACITY,
    LoadedGpuImage, MAX_LOCAL_MASKS, OverlayOptions, RawrGpuPipeline, ViewportProxyMode,
};
use egui_wgpu::wgpu;
use rawr_core::{CfaPattern, EditRecipe};
use rawr_decode::{DecodedImage, DecodedPixels};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;
use tracing::warn;

impl RawrGpuPipeline {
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
        let color_anchor_buf = crate::color_anchors::scratch(device);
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
            &color_anchor_buf,
            &mask_adjs_buf,
            &sub_masks_buf,
            &after_view,
            &self.ai_masks_view,
            &self.strands.view,
            &self.lens_blur_depth_view,
            &self.relight_depth_view,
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
            color_anchor_buf,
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

    pub(crate) fn encode_downsample_pass(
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
