//! Lazy-allocated GPU & high-speed CPU Layer Compositor and Pixel Studio Engine (`rawr-gpu`).
//!
//! Provides:
//! - [`ComposeGpuBlender`]: 0-VRAM-at-rest WGSL compute blender (`shaders/compose.wgsl`) supporting
//!   all 16 W3C/PDF blend modes, per-layer opacity/fill/clipping, R8 masks, and affine transforms.
//! - [`ImageLayerCache`]: bounded decoded external image layer cache (`<= 8` images).
//! - [`SelectionState`] & [`SelectionOp`]: scanline anti-aliased lasso, perceptual Magic Wand
//!   (contiguous BFS + global), boolean ops, invert, Gaussian-approx feather, morphological
//!   expand/contract, and mask export.
//! - [`apply_smart_filter`]: GaussianBlur, MotionBlur, RadialBlur, HighPass, UnsharpMask, SurfaceBlur.
//! - [`apply_liquify_mesh`]: parallel bilinear displacement warp renderer.
//! - [`apply_retouch_strokes`]: Dodge, Burn, Sponge, CloneStamp, HealBrush, Paint, Erase, and
//!   PatchTransfer (patch + content-aware move).
//! - [`render_sky_replacement_layer`]: 5 multi-octave procedural skies + custom image sky +
//!   foreground color harmonization tint.
//! - [`render_shape_layer`] & [`render_text_layer`]: anti-aliased SDF vector shapes and crisp
//!   full-ASCII scalable vector-stroke typography with stroke & drop shadow.
//! - [`ComposeRenderer`]: full bottom-to-top non-destructive document compositor and multi-layer
//!   PSD layer extractor ready for `rawr_export::encode_psd_multilayer_rgba8`.

mod adjustments;
mod assets;
mod blur;
mod canvas;
mod compositor;
mod cpu_blend;
mod gpu_blender;
mod image_cache;
mod layer_cache;
mod layer_effects;
mod layer_hash;
mod liquify;
mod psd_extract;
mod render16;
mod renderer;
mod retouch;
mod retouch16;
mod retouch_strokes;
mod selection;
mod shapes;
mod sky;
mod smart_filters;
mod text;

#[cfg(test)]
mod tests;

use rawr_core::{BlendIfSettings, BlendMode, LayerTransform};

pub use adjustments::apply_compose_adjustment;
pub use canvas::{
    apply_canvas_crop_straighten_r8, base_uv_to_cropped_uv, compose_layer_tree_order_bottom_to_top,
    cropped_uv_to_base_uv,
};
pub use cpu_blend::{blend_layer_cpu, blend_layer_cpu_ex, blend_layer_cpu_sized, blend_rgb_cpu};
pub use gpu_blender::{ComposeGpuBlender, EMBEDDED_COMPOSE_WGSL};
pub use image_cache::{CachedImageLayer, ImageLayerCache};
pub use layer_effects::apply_layer_effects;
pub use liquify::apply_liquify_mesh;
pub use renderer::{ComposePsdLayer, ComposeRenderOutput, ComposeRenderer};
pub use retouch::{build_frequency_separation_layers, flood_fill_rgba8};
pub use retouch_strokes::{apply_retouch_strokes, apply_retouch_strokes_ex};
pub use selection::{SelectionOp, SelectionState};
pub use shapes::render_shape_layer;
pub use sky::{SkyLayerRenderResult, render_sky_replacement_layer};
pub use smart_filters::apply_smart_filter;
pub use text::render_text_layer;

/// Full compositing options passed to GPU and CPU layer blenders.
#[derive(Clone, Copy)]
pub struct BlendLayerOptions<'a> {
    pub blend_mode: BlendMode,
    pub opacity: f32,
    pub fill_opacity: f32,
    pub clip_to_below: bool,
    pub transform: &'a LayerTransform,
    pub mask: Option<(&'a [u8], u32, u32, bool)>,
    pub mask_linked: bool,
    pub blend_if: &'a BlendIfSettings,
}
