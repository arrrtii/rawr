//! Capture the exact developed frame at click time, before overlays or later edits return.
use crate::{
    GpuError, HeadlessGpu, MAX_LOCAL_MASKS, OverlayOptions, RawrGpuPipeline, readback::display_u16,
    wgpu,
};
use rawr_core::{ComposeDocument, EditRecipe, mask_dependencies, mask_index};
use rayon::prelude::*;
use std::sync::mpsc;

impl OverlayOptions {
    pub fn capture(index: usize) -> Self {
        Self {
            selected_mask_overlay: Some(index),
            capture_mask: true,
            ..Default::default()
        }
    }
}

impl HeadlessGpu {
    /// Call immediately after rendering the full base on this worker. Read only
    /// alpha in strips and share it across layers referencing the same source.
    pub fn resolve_live_masks(
        &mut self,
        recipe: &EditRecipe,
        doc: &mut ComposeDocument,
    ) -> Result<(), GpuError> {
        let mut resolved = std::collections::HashMap::new();
        for layer in &mut doc.layers {
            let Some(mask) = &mut layer.mask else {
                continue;
            };
            let Some(id) = &mask.develop_id else { continue };
            let index = mask_index(&recipe.masks, id)
                .filter(|&idx| idx < MAX_LOCAL_MASKS)
                .filter(|&idx| {
                    mask_dependencies(&recipe.masks, idx)
                        .is_some_and(|deps| deps.into_iter().all(|i| !recipe.masks[i].ai_stale))
                })
                .ok_or_else(|| GpuError::InvalidMaskLink(id.clone()))?;
            let pixels = match resolved.entry(index) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    self.pipeline.update_develop(
                        &self.device,
                        &self.queue,
                        recipe,
                        OverlayOptions::capture(index),
                    );
                    let (width, height, alpha) = self
                        .pipeline
                        .readback_rows(&self.device, &self.queue, 1, |row, halves| {
                            for (a, rgba) in row.iter_mut().zip(halves.as_chunks::<4>().0) {
                                *a = ((u32::from(display_u16(rgba[3])) + 128) / 257) as u8;
                            }
                        })
                        .ok_or(GpuError::ReadbackFailed)?;
                    entry.insert((width, height, std::sync::Arc::new(alpha)))
                }
            };
            (mask.width, mask.height, mask.alpha_r8) = pixels.clone();
        }
        Ok(())
    }
}

/// A submitted GPU copy. No renderer lock or reference to the live viewport is needed to finish it.
pub struct MaskReadback {
    device: wgpu::Device,
    submission: wgpu::SubmissionIndex,
    staging: wgpu::Buffer,
    width: u32,
    height: u32,
    stride: u32,
}

impl RawrGpuPipeline {
    /// Queue a bounded sRGB snapshot for a detector. This never polls the device or maps
    /// the result on the calling thread. Large sources use the existing area-average pass.
    pub fn begin_mask_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        max_edge: u32,
    ) -> Option<MaskReadback> {
        let img = self.loaded.as_ref()?;
        if img.width == 0 || img.height == 0 || max_edge == 0 {
            return None;
        }
        let scale = (f64::from(max_edge) / f64::from(img.width.max(img.height))).min(1.0);
        let dim = |v| (f64::from(v) * scale).round().max(1.0) as u32;
        let (width, height) = (dim(img.width), dim(img.height));
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let stride = (width * 8).div_ceil(align) * align;
        let size = u64::from(stride) * u64::from(height);
        if size > device.limits().max_buffer_size {
            return None;
        }
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_mask_snapshot"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let proxy;
        let source = if scale < 1.0 {
            proxy = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rawr_mask_proxy"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            Self::encode_downsample_pass(
                device,
                queue,
                &self.downsample_bgl,
                &self.downsample_pipeline,
                &mut encoder,
                (&img.after_view, img.width, img.height),
                (&proxy.create_view(&Default::default()), width, height),
            );
            &proxy
        } else {
            &img.after_tex
        };
        encoder.copy_texture_to_buffer(
            source.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    bytes_per_row: Some(stride),
                    ..Default::default()
                },
            },
            source.size(),
        );
        let submission = queue.submit(Some(encoder.finish()));
        Some(MaskReadback {
            device: device.clone(),
            submission,
            staging,
            width,
            height,
            stride,
        })
    }
}

impl MaskReadback {
    /// Wait for just this copy and unpack padded half-float rows on the detector worker.
    pub fn finish(self) -> Option<(u32, u32, Vec<u16>)> {
        let (tx, rx) = mpsc::channel();
        let slice = self.staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(self.submission),
                timeout: None,
            })
            .ok()?;
        rx.recv().ok()?.ok()?;
        let view = slice.get_mapped_range().ok()?;
        let row_len = self.width as usize * 4;
        let mut pixels = vec![0u16; row_len * self.height as usize];
        pixels
            .par_chunks_exact_mut(row_len)
            .zip(view.par_chunks_exact(self.stride as usize))
            .for_each(|(dst, row)| {
                let halves: &[u16] = bytemuck::cast_slice(&row[..row_len * 2]);
                for (out, &bits) in dst.iter_mut().zip(halves) {
                    *out = display_u16(bits);
                }
            });
        drop(view);
        self.staging.unmap();
        Some((self.width, self.height, pixels))
    }
}
