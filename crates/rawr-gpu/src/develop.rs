use crate::masks_pack::{
    UploadedRasterLayerKey, fast_alpha_fingerprint, pack_masks, resample_alpha_r8_to_mask_dim,
};
use crate::optics_pack::{
    build_curve_lut_rgba32f, build_optics_pass_data, pack_spots, upload_curve_lut,
    upload_optics_field,
};
use crate::uniforms::{DevelopUniforms, MaskAdjustGpu, SpotGpu, SubMaskGpu};
use crate::{
    CompareMode, INITIAL_SPOTS_CAPACITY, INITIAL_SUBMASK_CAPACITY, LoadedGpuImage, MAX_LOCAL_MASKS,
    OverlayOptions, PrepassKey, RASTER_MASK_DIM, RawrGpuPipeline,
};
use bytemuck::Zeroable;
use egui_wgpu::wgpu;
use rawr_core::EditRecipe;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

impl RawrGpuPipeline {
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
            &img.color_anchor_buf,
            &img.mask_adjs_buf,
            &img.sub_masks_buf,
            &before_view,
            &self.ai_masks_view,
            &self.strands.view,
            &self.lens_blur_depth_view,
            &self.relight_depth_view,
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
        self.update_relight_depth(device, queue, recipe.relight.as_deref());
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
        let (mask_count, submask_count, mask_adjs, mut sub_masks, raster_layers) =
            pack_masks(&recipe.masks, width as f32 / height.max(1) as f32);
        let mut rebuild_develop_bg = false;
        let mut raster_changed = false;
        let max_tex_dim = device
            .limits()
            .max_texture_dimension_2d
            .max(RASTER_MASK_DIM);
        let mut size = wgpu::Extent3d {
            width: RASTER_MASK_DIM,
            height: RASTER_MASK_DIM,
            depth_or_array_layers: raster_layers.len().max(1) as u32,
        };
        for layer in &raster_layers {
            if layer.matte.is_some() {
                size.width = size.width.max(layer.width.min(max_tex_dim));
                size.height = size.height.max(layer.height.min(max_tex_dim));
            }
        }
        for sm in &mut sub_masks {
            if sm.header[0] == 5 {
                let tw = (sm.header[2] & 0xFFFF).min(max_tex_dim);
                let th = (sm.header[2] >> 16).min(max_tex_dim);
                sm.header[2] = tw | (th << 16);
            }
        }
        let current = self.ai_masks_tex.size();
        if !raster_layers.is_empty()
            && (current.width != size.width
                || current.height != size.height
                || current.depth_or_array_layers < size.depth_or_array_layers)
        {
            let (tex, view) = Self::create_ai_masks_texture(device, size);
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
            // The cache holds the immutable matte allocation alive. Editable legacy
            // rasters still require a fingerprint to detect in-place edits.
            let alpha_hash = if layer.matte.is_some() {
                0
            } else {
                fast_alpha_fingerprint(layer.alpha_r8)
            };
            let needs_upload = match &self.uploaded_raster_layers[layer_idx] {
                Some(cached) => {
                    cached.layer_id != layer.layer_id
                        || cached.width != layer.width
                        || cached.height != layer.height
                        || cached.alpha_ptr != alpha_ptr
                        || cached.alpha_len != alpha_len
                        || cached.matte.is_some() != layer.matte.is_some()
                        || cached.alpha_hash != alpha_hash
                }
                None => true,
            };
            if needs_upload {
                raster_changed = true;
                let (tw, th, layer_bytes) = if layer.matte.is_some() {
                    let tw = layer.width.min(max_tex_dim);
                    let th = layer.height.min(max_tex_dim);
                    (
                        tw,
                        th,
                        crate::masks_pack::resample_alpha_r8_to_dims(
                            layer.width,
                            layer.height,
                            layer.alpha_r8,
                            tw,
                            th,
                        ),
                    )
                } else {
                    (
                        RASTER_MASK_DIM,
                        RASTER_MASK_DIM,
                        resample_alpha_r8_to_mask_dim(layer.width, layer.height, layer.alpha_r8),
                    )
                };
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
                        bytes_per_row: Some(tw),
                        rows_per_image: Some(th),
                    },
                    wgpu::Extent3d {
                        width: tw,
                        height: th,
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
                    matte: layer.matte.cloned(),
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
        rebuild_develop_bg |= self.strands.prepare(
            device,
            [width, height],
            &mut sub_masks,
            prepass_dirty || raster_changed,
        );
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
                &img.color_anchor_buf,
                &img.mask_adjs_buf,
                &img.sub_masks_buf,
                &img.after_view,
                &self.ai_masks_view,
                &self.strands.view,
                &self.lens_blur_depth_view,
                &self.relight_depth_view,
                "rawr_develop_bg",
            );
        }

        queue.write_buffer(&img.mask_adjs_buf, 0, bytemuck::cast_slice(&mask_adjs));
        queue.write_buffer(&img.sub_masks_buf, 0, bytemuck::cast_slice(&sub_masks));

        // 4. Upload DevelopParams uniform
        let dev_start = Instant::now();
        let mut uniforms = DevelopUniforms::from_recipe(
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
        uniforms.scene_meta[1] = crate::color_anchors::upload(
            queue,
            &img.color_anchor_buf,
            recipe,
            width as f32 / height.max(1) as f32,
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

        self.strands.encode(
            device,
            &mut encoder,
            &img.pre_view,
            &self.ai_masks_view,
            &self.linear_sampler,
        );

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rawr_develop_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.develop_pipeline);
            pass.set_bind_group(0, &img.develop_bind_group, &[]);
            if uniforms.scene_meta[1] > 0 {
                // Reuse the exact same shader for 5x5 probes (z=3), reduction
                // (z=2), and full output (z=1). Dispatch boundaries synchronize
                // storage writes. No second full-image pass or readback.
                pass.dispatch_workgroups(1, 1, 3);
                pass.dispatch_workgroups(1, 1, 2);
            }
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
}
