use super::ComposeWorkspaceState;
use super::canvas::UV_FULL;
use super::canvas_overlays::paint_checkerboard;
use super::raster_ops::f32_to_u8;
use crate::theme;
use egui::{
    Align2, Color32, ColorImage, CornerRadius, FontId, Rect, Stroke, StrokeKind, TextureOptions,
    pos2,
};
use rawr_core::ComposeLayerKind;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub(super) const THUMB_SIZE: usize = 24;

impl ComposeWorkspaceState {
    pub(super) fn layer_thumb_content_hash(&self, idx: usize) -> u64 {
        let layer = &self.doc.layers[idx];
        let mut h = DefaultHasher::new();
        match &layer.kind {
            ComposeLayerKind::SmartRawBase => {
                0u8.hash(&mut h);
                self.base_width.hash(&mut h);
                self.base_height.hash(&mut h);
                (self.base_rgba8.as_ptr() as usize).hash(&mut h);
                self.base_rgba8.len().hash(&mut h);
            }
            ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8,
            } => {
                1u8.hash(&mut h);
                width.hash(&mut h);
                height.hash(&mut h);
                (Arc::as_ptr(rgba8) as usize).hash(&mut h);
                rgba8.len().hash(&mut h);
            }
            ComposeLayerKind::SolidFill { color_rgba } => {
                2u8.hash(&mut h);
                for c in color_rgba {
                    c.to_bits().hash(&mut h);
                }
            }
            ComposeLayerKind::GradientFill {
                start_rgba,
                end_rgba,
                start_uv,
                end_uv,
                radial,
            } => {
                3u8.hash(&mut h);
                for c in start_rgba.iter().chain(end_rgba.iter()) {
                    c.to_bits().hash(&mut h);
                }
                for v in start_uv.iter().chain(end_uv.iter()) {
                    v.to_bits().hash(&mut h);
                }
                radial.hash(&mut h);
            }
            ComposeLayerKind::Adjustment(_) => {
                4u8.hash(&mut h);
            }
            ComposeLayerKind::Text(spec) => {
                5u8.hash(&mut h);
                spec.text.hash(&mut h);
                spec.font_family.hash(&mut h);
                spec.bold.hash(&mut h);
                spec.italic.hash(&mut h);
                for c in spec.color_rgba {
                    c.to_bits().hash(&mut h);
                }
            }
            ComposeLayerKind::Shape {
                fill_rgba,
                stroke_rgba,
                stroke_width_px,
                ..
            } => {
                6u8.hash(&mut h);
                for c in fill_rgba.iter().chain(stroke_rgba.iter()) {
                    c.to_bits().hash(&mut h);
                }
                stroke_width_px.to_bits().hash(&mut h);
            }
            ComposeLayerKind::SkyReplacement(spec) => {
                7u8.hash(&mut h);
                spec.builtin_sky.label().hash(&mut h);
                spec.custom_sky_path.hash(&mut h);
            }
            ComposeLayerKind::ImageFile { path } => {
                8u8.hash(&mut h);
                path.hash(&mut h);
            }
            ComposeLayerKind::Group { .. } => {
                9u8.hash(&mut h);
            }
        }
        if let Some(mask) = &layer.mask {
            true.hash(&mut h);
            mask.width.hash(&mut h);
            mask.height.hash(&mut h);
            mask.inverted.hash(&mut h);
            mask.feather_px.to_bits().hash(&mut h);
            (Arc::as_ptr(&mask.alpha_r8) as usize).hash(&mut h);
            mask.alpha_r8.len().hash(&mut h);
        } else {
            false.hash(&mut h);
        }
        h.finish()
    }

    pub(super) fn get_or_update_layer_thumb(
        &mut self,
        ctx: &egui::Context,
        idx: usize,
    ) -> Option<egui::TextureId> {
        let layer_id = self.doc.layers[idx].id.clone();
        let is_raster = matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::SmartRawBase | ComposeLayerKind::PixelLayer { .. }
        );
        if !is_raster {
            return None;
        }
        let cache_key = (self.layer_thumb_content_hash(idx), self.base_revision);
        if let Some((cached_key, tex)) = self.thumb_cache.get(&layer_id)
            && *cached_key == Some(cache_key)
        {
            return Some(tex.id());
        }
        let (src, sw, sh): (&[u8], u32, u32) = match &self.doc.layers[idx].kind {
            ComposeLayerKind::SmartRawBase => (&self.base_rgba8, self.base_width, self.base_height),
            ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8,
            } => (rgba8, *width, *height),
            _ => return None,
        };
        if sw == 0 || sh == 0 || src.len() != (sw as usize) * (sh as usize) * 4 {
            return None;
        }
        let mut thumb_rgba = vec![0u8; THUMB_SIZE * THUMB_SIZE * 4];
        for ty in 0..THUMB_SIZE {
            let sy = ((ty * sh as usize) / THUMB_SIZE).min(sh as usize - 1);
            for tx in 0..THUMB_SIZE {
                let sx = ((tx * sw as usize) / THUMB_SIZE).min(sw as usize - 1);
                let sp = (sy * sw as usize + sx) * 4;
                let dp = (ty * THUMB_SIZE + tx) * 4;
                thumb_rgba[dp..dp + 4].copy_from_slice(&src[sp..sp + 4]);
            }
        }
        let img = ColorImage::from_rgba_unmultiplied([THUMB_SIZE, THUMB_SIZE], &thumb_rgba);
        if let Some((cached_key, tex)) = self.thumb_cache.get_mut(&layer_id) {
            tex.set(img, TextureOptions::LINEAR);
            *cached_key = Some(cache_key);
            return Some(tex.id());
        }
        let tex = ctx.load_texture(
            format!("rawr_compose_thumb_{layer_id}"),
            img,
            TextureOptions::LINEAR,
        );
        let tid = tex.id();
        self.thumb_cache.insert(layer_id, (Some(cache_key), tex));
        Some(tid)
    }
}

pub(super) fn paint_layer_thumbnail(
    painter: &egui::Painter,
    rect: Rect,
    kind: &ComposeLayerKind,
    raster_tex: Option<egui::TextureId>,
) {
    paint_checkerboard(painter, rect, 6.0);
    if let Some(tid) = raster_tex {
        painter.image(tid, rect, UV_FULL, Color32::WHITE);
    } else {
        match kind {
            ComposeLayerKind::SolidFill { color_rgba } => {
                painter.rect_filled(
                    rect,
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(
                        f32_to_u8(color_rgba[0]),
                        f32_to_u8(color_rgba[1]),
                        f32_to_u8(color_rgba[2]),
                        f32_to_u8(color_rgba[3]),
                    ),
                );
            }
            ComposeLayerKind::GradientFill {
                start_rgba,
                end_rgba,
                ..
            } => {
                let top_r = Rect::from_min_max(rect.min, pos2(rect.right(), rect.center().y));
                let bot_r = Rect::from_min_max(pos2(rect.left(), rect.center().y), rect.max);
                painter.rect_filled(
                    top_r,
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(
                        f32_to_u8(start_rgba[0]),
                        f32_to_u8(start_rgba[1]),
                        f32_to_u8(start_rgba[2]),
                        255,
                    ),
                );
                painter.rect_filled(
                    bot_r,
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(
                        f32_to_u8(end_rgba[0]),
                        f32_to_u8(end_rgba[1]),
                        f32_to_u8(end_rgba[2]),
                        255,
                    ),
                );
            }
            ComposeLayerKind::Adjustment(_) => {
                painter.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(55, 62, 78));
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "A",
                    FontId::monospace(11.0),
                    Color32::from_rgb(190, 215, 255),
                );
            }
            ComposeLayerKind::Text(spec) => {
                painter.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(36, 36, 40));
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "T",
                    FontId::proportional(13.0),
                    Color32::from_rgb(
                        f32_to_u8(spec.color_rgba[0]),
                        f32_to_u8(spec.color_rgba[1]),
                        f32_to_u8(spec.color_rgba[2]),
                    ),
                );
            }
            ComposeLayerKind::Shape {
                fill_rgba,
                stroke_rgba,
                ..
            } => {
                let inner = rect.shrink(4.0);
                painter.rect_filled(
                    inner,
                    CornerRadius::same(2),
                    Color32::from_rgba_unmultiplied(
                        f32_to_u8(fill_rgba[0]),
                        f32_to_u8(fill_rgba[1]),
                        f32_to_u8(fill_rgba[2]),
                        f32_to_u8(fill_rgba[3].max(0.4)),
                    ),
                );
                painter.rect_stroke(
                    inner,
                    CornerRadius::same(2),
                    Stroke::new(
                        1.2,
                        Color32::from_rgb(
                            f32_to_u8(stroke_rgba[0]),
                            f32_to_u8(stroke_rgba[1]),
                            f32_to_u8(stroke_rgba[2]),
                        ),
                    ),
                    StrokeKind::Outside,
                );
            }
            ComposeLayerKind::SkyReplacement(_) => {
                painter.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(65, 110, 175));
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "S",
                    FontId::monospace(10.0),
                    Color32::from_rgb(255, 225, 160),
                );
            }
            ComposeLayerKind::ImageFile { .. } => {
                painter.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(58, 72, 62));
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "I",
                    FontId::monospace(10.0),
                    Color32::WHITE,
                );
            }
            _ => {}
        }
    }
    painter.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Outside,
    );
}
