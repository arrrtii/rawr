use crate::{CompareMode, GpuError, GpuHistogram, OverlayOptions, RawrGpuPipeline};
use egui_wgpu::wgpu;
use rawr_color::{DcpProfile, Lut3D};
use rawr_core::EditRecipe;
use rawr_decode::{DecodedImage, DecodedPixels};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::warn;

pub(crate) fn display_u16(bits: u16) -> u16 {
    let v = half::f16::from_bits(bits).to_f32();
    if v.is_finite() {
        (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
    } else {
        0
    }
}

impl RawrGpuPipeline {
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
        self.readback_rows(device, queue, 4, |row, halves| {
            for (dst, &bits) in row.iter_mut().zip(halves) {
                *dst = display_u16(bits);
            }
        })
    }

    pub(crate) fn readback_rows<T: Send + Clone + Default>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        channels: usize,
        convert: impl Fn(&mut [T], &[u16]) + Sync,
    ) -> Option<(u32, u32, Vec<T>)> {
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

        let row_samples = (width as usize).checked_mul(channels)?;
        let total_samples = row_samples.checked_mul(height as usize)?;
        let mut out = vec![T::default(); total_samples];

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
                let dst_start = (y as usize) * row_samples;
                let dst_end = dst_start + (strip_h as usize) * row_samples;
                out[dst_start..dst_end]
                    .par_chunks_exact_mut(row_samples)
                    .enumerate()
                    .for_each(|(local_y, dst_row)| {
                        let row = &raw_bytes[local_y * stride..local_y * stride + row_len];
                        let halves: &[u16] = bytemuck::cast_slice(row);
                        convert(dst_row, halves);
                    });
            }
            staging.unmap();
            y += strip_h;
        }

        Some((width, height, out))
    }

    /// Validates that `decoded` has non-zero dimensions fitting within `max_dim` and a
    /// matching pixel buffer length so full-resolution renders never silently crop or overrun.
    pub fn validate_full_res_decoded_for_limit(
        decoded: &DecodedImage,
        max_dim: u32,
    ) -> Result<(), GpuError> {
        let w = decoded.width;
        let h = decoded.height;
        if w == 0 || h == 0 {
            return Err(GpuError::InvalidPixelBuffer {
                width: w,
                height: h,
                expected: 1,
                actual: 0,
            });
        }
        if w > max_dim || h > max_dim {
            return Err(GpuError::UnsupportedDimensions {
                width: w,
                height: h,
                max_dim,
            });
        }
        let pixels =
            (w as usize)
                .checked_mul(h as usize)
                .ok_or(GpuError::UnsupportedDimensions {
                    width: w,
                    height: h,
                    max_dim,
                })?;
        match &decoded.pixels {
            DecodedPixels::RawMosaic { samples, .. } => {
                if samples.len() < pixels {
                    return Err(GpuError::InvalidPixelBuffer {
                        width: w,
                        height: h,
                        expected: pixels,
                        actual: samples.len(),
                    });
                }
            }
            DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
                let expected = pixels
                    .checked_mul(4)
                    .ok_or(GpuError::UnsupportedDimensions {
                        width: w,
                        height: h,
                        max_dim,
                    })?;
                if rgba_f16.len() < expected {
                    return Err(GpuError::InvalidPixelBuffer {
                        width: w,
                        height: h,
                        expected,
                        actual: rgba_f16.len(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Runs the complete 6-stage GPU pipeline on `decoded` + `recipe` with all diagnostic
    /// overlays disabled and returns tightly packed 16-bit sRGB RGBA pixels `(w, h, Vec<u16>)`.
    ///
    /// Rejects unsupported dimensions (`> device.limits().max_texture_dimension_2d`) and
    /// malformed pixel buffers upfront with a typed [`GpuError`] rather than silently cropping.
    pub fn try_render_decoded_to_rgba16_srgb(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        decoded: &DecodedImage,
        recipe: &EditRecipe,
    ) -> Result<(u32, u32, Vec<u16>), GpuError> {
        self.render_decoded_at_size(device, queue, decoded, recipe, None)
    }

    /// Render a reduced working copy for comparison, with the same transforms as export.
    pub fn try_render_preview_rgba16_srgb(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        decoded: &DecodedImage,
        recipe: &EditRecipe,
    ) -> Result<(u32, u32, Vec<u16>), GpuError> {
        self.try_render_analysis_rgba16_srgb(device, queue, decoded, recipe, 640)
    }

    /// Render a working copy for analysis, preserving the geometry and color
    /// transforms used for export. The long edge is capped at 4096 pixels.
    pub fn try_render_analysis_rgba16_srgb(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        decoded: &DecodedImage,
        recipe: &EditRecipe,
        max_edge: u32,
    ) -> Result<(u32, u32, Vec<u16>), GpuError> {
        self.render_decoded_at_size(
            device,
            queue,
            decoded,
            recipe,
            Some(max_edge.clamp(1, 4096)),
        )
    }

    /// Matting gets a fresh, overlay-free render independent of viewport zoom and proxy mode.
    pub fn render_matting_input(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        decoded: &DecodedImage,
        recipe: &EditRecipe,
    ) -> Result<(u32, u32, Vec<u16>), GpuError> {
        self.render_decoded_at_size(
            device,
            queue,
            decoded,
            recipe,
            Some(rawr_core::MAX_MATTE_DIM),
        )
    }

    fn render_decoded_at_size(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        decoded: &DecodedImage,
        recipe: &EditRecipe,
        working_limit: Option<u32>,
    ) -> Result<(u32, u32, Vec<u16>), GpuError> {
        let max_dim = device.limits().max_texture_dimension_2d;
        Self::validate_full_res_decoded_for_limit(decoded, max_dim)?;

        // Unconditionally resolve and apply both DCP matrix and 3D LUT for this recipe so
        // a previous photo's DCP profile or .cube LUT can never leak onto the next photo.
        // In strict full-resolution export mode, missing or unreadable color transforms fail
        // explicitly rather than silently rendering with wrong colors.
        let dcp_mat = match recipe.dcp_path.as_deref() {
            Some(p) => {
                let dcp = DcpProfile::from_file(Path::new(p)).map_err(|e| {
                    GpuError::ColorTransformLoad {
                        kind: "DCP profile",
                        path: p.to_owned(),
                        detail: e.to_string(),
                    }
                })?;
                let mat = dcp
                    .camera_to_rec2020()
                    .ok_or_else(|| GpuError::ColorTransformLoad {
                        kind: "DCP profile",
                        path: p.to_owned(),
                        detail: "profile does not contain a usable ColorMatrix".to_owned(),
                    })?;
                Some(mat)
            }
            None => None,
        };
        self.set_dcp_matrix(device, queue, dcp_mat);

        let lut = match recipe.lut_path.as_deref() {
            Some(p) => {
                let loaded =
                    Lut3D::from_file(Path::new(p)).map_err(|e| GpuError::ColorTransformLoad {
                        kind: "3D LUT",
                        path: p.to_owned(),
                        detail: e.to_string(),
                    })?;
                Some(loaded)
            }
            None => None,
        };
        self.set_cube_lut(device, queue, lut.as_ref());

        // Only explicit preview and matting requests set a limit. Never allocate a lazy `before_tex`.
        let saved_compare = self.compare_mode;
        self.compare_mode = CompareMode::After;
        self.load_decoded_image_with_proxy_limit(
            device,
            queue,
            decoded,
            recipe,
            OverlayOptions::default(),
            working_limit,
        );
        self.compare_mode = saved_compare;
        self.poll_histogram(device, true);
        self.readback_after_rgba16_srgb(device, queue)
            .ok_or(GpuError::ReadbackFailed)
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
        match self.try_render_decoded_to_rgba16_srgb(device, queue, decoded, recipe) {
            Ok(rendered) => Some(rendered),
            Err(err) => {
                warn!("Full-resolution GPU render rejected/failed: {err}");
                None
            }
        }
    }
}
