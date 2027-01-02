mod brush;
mod color_anchors;
mod color_profiles;
mod color_replacement;
mod depth_edges;
mod develop_core;
mod hdr_viewport;
mod live_masks;
mod masks_raster;
mod masks_vector;
mod pipeline_safety;
mod relight;
mod strands;

use crate::{GpuError, HeadlessGpu};
use rawr_core::PhotoMetadata;
use rawr_decode::{DecodedImage, DecodedPixels};

/// Shared headless GPU constructor for all `rawr-gpu` tests.
///
/// - When `RAWR_FORCE_FALLBACK_ADAPTER` is set (`!= ""` and `!= "0"`), ANY initialization
///   failure panics immediately (never silently skips).
/// - Otherwise, only `GpuError::NoAdapter` permits skipping; unexpected device/driver errors
///   fail the test loudly.
pub(crate) fn require_headless_gpu() -> Option<HeadlessGpu> {
    let force_fallback =
        std::env::var_os("RAWR_FORCE_FALLBACK_ADAPTER").is_some_and(|v| !v.is_empty() && v != "0");
    match HeadlessGpu::new() {
        Ok(gpu) => Some(gpu),
        Err(err) if force_fallback => {
            panic!(
                "RAWR_FORCE_FALLBACK_ADAPTER is explicitly enabled, so HeadlessGpu::new() MUST NOT fail or skip: {err}"
            );
        }
        Err(GpuError::NoAdapter) => {
            eprintln!("Skipping headless GPU test: no hardware or software adapter available");
            None
        }
        Err(err) => {
            panic!("HeadlessGpu::new() encountered unexpected GPU device error: {err}");
        }
    }
}

fn make_synthetic_linear_image(
    width: u32,
    height: u32,
    pixel_fn: impl Fn(u32, u32) -> [f32; 3],
) -> DecodedImage {
    let mut rgba_f16 = Vec::with_capacity((width as usize) * (height as usize) * 4);
    let one = half::f16::from_f32(1.0).to_bits();
    for y in 0..height {
        for x in 0..width {
            let rgb = pixel_fn(x, y);
            rgba_f16.push(half::f16::from_f32(rgb[0]).to_bits());
            rgba_f16.push(half::f16::from_f32(rgb[1]).to_bits());
            rgba_f16.push(half::f16::from_f32(rgb[2]).to_bits());
            rgba_f16.push(one);
        }
    }
    DecodedImage {
        width,
        height,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata: PhotoMetadata::default(),
    }
}
