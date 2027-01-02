//! Bounded, cursor-local readback of the developed texture for color tools.
use crate::{RawrGpuPipeline, readback::display_u16, wgpu};
use std::sync::{Arc, OnceLock};
use std::task::Poll;

const SIDE: u32 = 128;
const STRIDE: u32 = SIDE * 8; // Rgba16Float, aligned to COPY_BYTES_PER_ROW_ALIGNMENT.

/// A 9 by 9 neighborhood of display-referred sRGB pixels, clamped at photo edges.
pub type ColorPatch = [[[u16; 3]; 9]; 9];

/// Reuse neighboring pixels as the cursor moves. Discard on image or recipe changes.
pub struct ColorSampleTile {
    origin: [u32; 2],
    buffer: wgpu::Buffer,
    mapped: Arc<OnceLock<bool>>,
}

impl ColorSampleTile {
    fn request(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        center: [u32; 2],
    ) -> Self {
        let start =
            |c: u32, length: u32| c.saturating_sub(SIDE / 2).min(length.saturating_sub(SIDE));
        let x = start(center[0], texture.width());
        let y = start(center[1], texture.height());
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_color_sample_tile"),
            size: u64::from(STRIDE * SIDE),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d { x, y, z: 0 },
                ..texture.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    bytes_per_row: Some(STRIDE),
                    ..Default::default()
                },
            },
            wgpu::Extent3d {
                width: SIDE.min(texture.width()),
                height: SIDE.min(texture.height()),
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let mapped = Arc::new(OnceLock::new());
        let ready = Arc::clone(&mapped);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = ready.set(result.is_ok());
            });
        Self {
            origin: [x, y],
            buffer,
            mapped,
        }
    }
}

impl RawrGpuPipeline {
    /// Hover polls without waiting. An explicit click can wait for the same tile.
    pub fn sample_color_patch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cache: &mut Option<ColorSampleTile>,
        uv: [f32; 2],
        blocking: bool,
    ) -> Poll<Option<ColorPatch>> {
        self.sample_f16_patch(device, queue, cache, uv, blocking)
            .map(|patch| patch.map(|rows| rows.map(|row| row.map(|rgb| rgb.map(display_u16)))))
    }

    /// Sample the same 5x5 frame shown by the hovering eyedropper, retaining
    /// all four HDR stops instead of clipping the anchor to the SDR swatch.
    pub fn poll_anchor_rgb(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cache: &mut Option<ColorSampleTile>,
        uv: [f32; 2],
    ) -> Poll<Option<[f32; 3]>> {
        let tile = match self.sample_f16_patch(device, queue, cache, uv, false) {
            Poll::Ready(Some(tile)) => tile,
            Poll::Ready(None) => return Poll::Ready(None),
            Poll::Pending => return Poll::Pending,
        };
        let mut sum = [0.; 3];
        for row in &tile[2..7] {
            for pixel in &row[2..7] {
                for (acc, &bits) in sum.iter_mut().zip(pixel) {
                    *acc += half::f16::from_bits(bits).to_f32();
                }
            }
        }
        Poll::Ready(Some(sum.map(|v| (v / 25.).clamp(0., 16.))))
    }

    fn sample_f16_patch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cache: &mut Option<ColorSampleTile>,
        uv: [f32; 2],
        blocking: bool,
    ) -> Poll<Option<ColorPatch>> {
        let Some(img) = &self.loaded else {
            return Poll::Ready(None);
        };
        let xs = sample_axis(uv[0], img.width);
        let ys = sample_axis(uv[1], img.height);
        let covers = |tile: &ColorSampleTile| {
            let [x, y] = tile.origin;
            xs[0] >= x && xs[8] < x + SIDE && ys[0] >= y && ys[8] < y + SIDE
        };
        if !cache.as_ref().is_some_and(covers) {
            *cache = Some(ColorSampleTile::request(
                device,
                queue,
                &img.after_tex,
                [xs[4], ys[4]],
            ));
        }
        let Some(tile) = cache else {
            return Poll::Ready(None);
        };
        if tile.mapped.get().is_none() {
            let mode = if blocking {
                wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                }
            } else {
                wgpu::PollType::Poll
            };
            if device.poll(mode).is_err() {
                return Poll::Ready(None);
            }
        }
        match tile.mapped.get() {
            None if !blocking => return Poll::Pending,
            Some(true) => {}
            _ => return Poll::Ready(None),
        }
        let Ok(view) = tile.buffer.slice(..).get_mapped_range() else {
            return Poll::Ready(None);
        };
        let data: &[u16] = bytemuck::cast_slice(&view);
        let [left, top] = tile.origin;
        Poll::Ready(Some(ys.map(|y| {
            xs.map(|x| {
                let i = (((y - top) * SIDE + x - left) * 4) as usize;
                [data[i], data[i + 1], data[i + 2]]
            })
        })))
    }
}

fn sample_axis(uv: f32, len: u32) -> [u32; 9] {
    let last = len.saturating_sub(1);
    let center = (uv.clamp(0.0, 1.0) * last as f32).round() as i32;
    std::array::from_fn(|i| (center + i as i32 - 4).clamp(0, last as i32) as u32)
}
