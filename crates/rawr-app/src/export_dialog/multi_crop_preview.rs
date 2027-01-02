//! Non-blocking background preview & smart subject/portrait focal analysis for
//! Intelligent Multi-Crop inside the Export dialog and full-resolution export worker.

use rawr_ai::{AiMaskTarget, detect_faces, generate_semantic_mask};
use rawr_export::{SmartFocalAnalysis, analyze_focal_from_rgba16_srgb, combine_focal_cues};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc;

/// Maximum working long edge for fast offline smart subject/face analysis.
const SMART_ANALYSIS_MAX_EDGE: u32 = 256;
/// Maximum long edge uploaded to egui for the Export dialog Multi-Crop preview canvas.
pub(crate) const PREVIEW_MAX_EDGE: u32 = 384;
/// Upper bound on cached per-photo smart focal analyses held in dialog state.
const MAX_CACHED_FOCALS: usize = 64;

/// Lightweight descriptor for one photo shown in the Multi-Crop preview header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiCropPreviewItem {
    pub photo_key: String,
    pub display_name: String,
    pub path: Option<PathBuf>,
    pub is_active_photo: bool,
}

/// Narrow read-only preview context passed from `RawrApp::export_dialog` to `ExportDialogState`.
#[derive(Debug, Clone, Default)]
pub struct MultiCropScopePreview {
    pub total_photos: usize,
    pub current: Option<MultiCropPreviewItem>,
}

/// Completed background preview payload delivered back to the UI thread.
pub(crate) struct MultiCropPreviewResult {
    pub(crate) generation: u64,
    pub(crate) request_key: String,
    pub(crate) photo_key: String,
    pub(crate) color_image: Option<egui::ColorImage>,
    pub(crate) source_dims: Option<(u32, u32)>,
    pub(crate) source_dims_exact: bool,
    pub(crate) smart_focal: SmartFocalAnalysis,
}

/// Non-blocking UI-local preview texture + smart focal cache for the Export dialog.
#[derive(Default)]
pub(crate) struct MultiCropPreviewCache {
    generation: u64,
    in_flight_key: Option<String>,
    ready_key: Option<String>,
    ready_photo_key: Option<String>,
    texture: Option<egui::TextureHandle>,
    source_dims: Option<(u32, u32)>,
    source_dims_exact: bool,
    smart_focal_by_photo: HashMap<String, SmartFocalAnalysis>,
    rx: Option<mpsc::Receiver<MultiCropPreviewResult>>,
}

impl MultiCropPreviewCache {
    pub(crate) fn poll(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.rx else {
            return;
        };
        let done = match rx.try_recv() {
            Ok(res) => Some(res),
            Err(mpsc::TryRecvError::Disconnected) => {
                self.rx = None;
                self.in_flight_key = None;
                return;
            }
            Err(mpsc::TryRecvError::Empty) => None,
        };
        let Some(res) = done else {
            return;
        };
        self.rx = None;
        if res.generation != self.generation {
            return;
        }
        self.in_flight_key = None;
        self.ready_key = Some(res.request_key);
        self.ready_photo_key = Some(res.photo_key.clone());
        self.source_dims = res.source_dims;
        self.source_dims_exact = res.source_dims_exact;
        if let Some(color_img) = res.color_image {
            let handle = ctx.load_texture(
                "rawr_export_multi_crop_preview",
                color_img,
                egui::TextureOptions::LINEAR,
            );
            self.texture = Some(handle);
        } else {
            self.texture = None;
        }
        self.insert_smart_focal(res.photo_key, res.smart_focal);
    }

    pub(crate) fn needs_request(&self, request_key: &str) -> bool {
        // One detection at a time. Completion wakes the UI, which requests only the
        // latest selection even if the user paged through dozens of thumbnails.
        self.ready_key.as_deref() != Some(request_key) && self.in_flight_key.is_none()
    }

    pub(crate) fn is_loading(&self) -> bool {
        self.in_flight_key.is_some()
    }

    pub(crate) fn begin_request(
        &mut self,
        request_key: String,
        photo_key: String,
    ) -> (u64, mpsc::Sender<MultiCropPreviewResult>) {
        self.generation = self.generation.saturating_add(1);
        if self.ready_photo_key.as_deref() != Some(photo_key.as_str()) {
            self.texture = None;
            self.source_dims = None;
            self.source_dims_exact = false;
        }
        self.in_flight_key = Some(request_key);
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        (self.generation, tx)
    }

    pub(crate) fn invalidate_current(&mut self) {
        self.generation = self.generation.saturating_add(1);
        self.in_flight_key = None;
        self.ready_key = None;
        self.rx = None;
    }

    pub(crate) fn clear_inflight(&mut self) {
        if self.rx.is_some() {
            self.generation = self.generation.saturating_add(1);
            self.rx = None;
            self.in_flight_key = None;
        }
    }

    pub(crate) fn smart_focal_for(&self, photo_key: &str) -> Option<&SmartFocalAnalysis> {
        self.smart_focal_by_photo.get(photo_key)
    }

    pub(crate) fn preview_texture_for(&self, photo_key: &str) -> Option<&egui::TextureHandle> {
        (self.ready_photo_key.as_deref() == Some(photo_key))
            .then_some(self.texture.as_ref())
            .flatten()
    }

    pub(crate) fn preview_dims_for(&self, photo_key: &str) -> Option<(u32, u32, bool)> {
        if self.ready_photo_key.as_deref() == Some(photo_key) {
            self.source_dims
                .map(|(w, h)| (w, h, self.source_dims_exact))
        } else {
            None
        }
    }

    #[cfg(test)]
    pub(crate) fn seed_for_test(
        &mut self,
        photo_key: &str,
        dims: (u32, u32),
        smart_focal: SmartFocalAnalysis,
    ) {
        self.ready_key = Some(photo_key.to_owned());
        self.ready_photo_key = Some(photo_key.to_owned());
        self.source_dims = Some(dims);
        self.source_dims_exact = true;
        self.insert_smart_focal(photo_key.to_owned(), smart_focal);
    }

    fn insert_smart_focal(&mut self, photo_key: String, focal: SmartFocalAnalysis) {
        if self.smart_focal_by_photo.len() >= MAX_CACHED_FOCALS
            && !self.smart_focal_by_photo.contains_key(&photo_key)
        {
            self.smart_focal_by_photo.clear();
        }
        self.smart_focal_by_photo.insert(photo_key, focal);
    }
}

/// Runs fast offline Smart Subject + Portrait Face focal analysis on a 16-bit sRGB RGBA buffer.
///
/// Downsamples once to `<= 256 px` long edge so both 384px previews and 60 MP full-resolution
/// exports analyze in a few milliseconds with identical results.
pub(crate) fn analyze_smart_focal_rgba16(
    rgba16: &[u16],
    width: u32,
    height: u32,
) -> SmartFocalAnalysis {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width < 2 || height < 2 || rgba16.len() < expected {
        return SmartFocalAnalysis::default();
    }
    let (sw, sh, rgba16_small, rgb8_small) =
        downsample_rgba16_for_analysis(rgba16, width, height, SMART_ANALYSIS_MAX_EDGE);
    analyze_smart_focal_small(&rgba16_small, &rgb8_small, sw, sh)
}

/// Runs fast offline Smart Subject + Portrait Face focal analysis on an 8-bit sRGB RGBA buffer.
pub(crate) fn analyze_smart_focal_rgba8(
    rgba8: &[u8],
    width: u32,
    height: u32,
) -> SmartFocalAnalysis {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width < 2 || height < 2 || rgba8.len() < expected {
        return SmartFocalAnalysis::default();
    }
    let (sw, sh, rgba16_small, rgb8_small) =
        downsample_rgba8_for_analysis(rgba8, width, height, SMART_ANALYSIS_MAX_EDGE);
    analyze_smart_focal_small(&rgba16_small, &rgb8_small, sw, sh)
}

fn analyze_smart_focal_small(
    rgba16_small: &[u16],
    rgb8_small: &[u8],
    w: u32,
    h: u32,
) -> SmartFocalAnalysis {
    let saliency = analyze_focal_from_rgba16_srgb(rgba16_small, w, h);
    let face_boxes: Vec<[f32; 4]> = detect_faces(rgb8_small, w, h)
        .into_iter()
        .map(|f| f.box_uv)
        .collect();
    if !face_boxes.is_empty() {
        return combine_focal_cues(saliency, None, &face_boxes);
    }
    let subject_mask = if w >= 12 && h >= 12 {
        Some(generate_semantic_mask(
            rgba16_small,
            w,
            h,
            AiMaskTarget::Subject,
            128,
        ))
    } else {
        None
    };
    let mask_ref = subject_mask
        .as_ref()
        .map(|m| (m.alpha_r8.as_slice(), m.width, m.height));
    combine_focal_cues(saliency, mask_ref, &[])
}

/// Converts a 16-bit sRGB RGBA image to a compact `egui::ColorImage` (`<= max_edge`).
pub(crate) fn rgba16_to_preview_color_image(
    rgba16: &[u16],
    width: u32,
    height: u32,
    max_edge: u32,
) -> Option<egui::ColorImage> {
    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    if width == 0 || height == 0 || rgba16.len() < expected {
        return None;
    }
    let (dw, dh) = scaled_dims(width, height, max_edge);
    let mut rgba8 = vec![0u8; (dw as usize) * (dh as usize) * 4];
    let sw = width as usize;
    let sh = height as usize;
    let dw_u = dw as usize;
    let dh_u = dh as usize;
    for y in 0..dh_u {
        let sy = ((y * sh) / dh_u).min(sh - 1);
        for x in 0..dw_u {
            let sx = ((x * sw) / dw_u).min(sw - 1);
            let src = (sy * sw + sx) * 4;
            let dst = (y * dw_u + x) * 4;
            rgba8[dst] = u16_to_u8(rgba16[src]);
            rgba8[dst + 1] = u16_to_u8(rgba16[src + 1]);
            rgba8[dst + 2] = u16_to_u8(rgba16[src + 2]);
            rgba8[dst + 3] = 255;
        }
    }
    Some(egui::ColorImage::from_rgba_unmultiplied(
        [dw_u, dh_u],
        &rgba8,
    ))
}

/// Converts an 8-bit sRGB RGBA buffer to an `egui::ColorImage` (`<= max_edge`).
pub(crate) fn rgba8_to_preview_color_image(
    rgba8: &[u8],
    width: u32,
    height: u32,
    max_edge: u32,
) -> Option<egui::ColorImage> {
    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    if width == 0 || height == 0 || rgba8.len() < expected {
        return None;
    }
    let (dw, dh) = scaled_dims(width, height, max_edge);
    if dw == width && dh == height {
        return Some(egui::ColorImage::from_rgba_unmultiplied(
            [width as usize, height as usize],
            &rgba8[..expected],
        ));
    }
    let mut out = vec![0u8; (dw as usize) * (dh as usize) * 4];
    let sw = width as usize;
    let sh = height as usize;
    let dw_u = dw as usize;
    let dh_u = dh as usize;
    for y in 0..dh_u {
        let sy = ((y * sh) / dh_u).min(sh - 1);
        for x in 0..dw_u {
            let sx = ((x * sw) / dw_u).min(sw - 1);
            let src = (sy * sw + sx) * 4;
            let dst = (y * dw_u + x) * 4;
            out[dst..dst + 4].copy_from_slice(&rgba8[src..src + 4]);
            out[dst + 3] = 255;
        }
    }
    Some(egui::ColorImage::from_rgba_unmultiplied([dw_u, dh_u], &out))
}

fn scaled_dims(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    let long = width.max(height);
    if max_edge == 0 || long <= max_edge {
        return (width.max(1), height.max(1));
    }
    let scale = f64::from(max_edge) / f64::from(long);
    let w = (f64::from(width) * scale).round().max(1.0) as u32;
    let h = (f64::from(height) * scale).round().max(1.0) as u32;
    (w, h)
}

fn downsample_rgba16_for_analysis(
    rgba16: &[u16],
    width: u32,
    height: u32,
    max_edge: u32,
) -> (u32, u32, Vec<u16>, Vec<u8>) {
    let (dw, dh) = scaled_dims(width, height, max_edge);
    let sw = width as usize;
    let sh = height as usize;
    let dw_u = dw as usize;
    let dh_u = dh as usize;
    let mut out16 = vec![0u16; dw_u * dh_u * 4];
    let mut out8 = vec![0u8; dw_u * dh_u * 3];

    for y in 0..dh_u {
        let sy0 = (y * sh) / dh_u;
        let sy1 = (((y + 1) * sh) / dh_u).max(sy0 + 1).min(sh);
        let step_y = ((sy1 - sy0) / 2).max(1);
        for x in 0..dw_u {
            let sx0 = (x * sw) / dw_u;
            let sx1 = (((x + 1) * sw) / dw_u).max(sx0 + 1).min(sw);
            let step_x = ((sx1 - sx0) / 2).max(1);
            let mut acc = [0u64; 3];
            let mut cnt = 0u64;
            let mut sy = sy0;
            while sy < sy1 {
                let mut sx = sx0;
                while sx < sx1 {
                    let i = (sy * sw + sx) * 4;
                    acc[0] += u64::from(rgba16[i]);
                    acc[1] += u64::from(rgba16[i + 1]);
                    acc[2] += u64::from(rgba16[i + 2]);
                    cnt += 1;
                    sx += step_x;
                }
                sy += step_y;
            }
            let r16 = (acc[0] / cnt.max(1)) as u16;
            let g16 = (acc[1] / cnt.max(1)) as u16;
            let b16 = (acc[2] / cnt.max(1)) as u16;
            let d4 = (y * dw_u + x) * 4;
            out16[d4] = r16;
            out16[d4 + 1] = g16;
            out16[d4 + 2] = b16;
            out16[d4 + 3] = u16::MAX;
            let d3 = (y * dw_u + x) * 3;
            out8[d3] = u16_to_u8(r16);
            out8[d3 + 1] = u16_to_u8(g16);
            out8[d3 + 2] = u16_to_u8(b16);
        }
    }

    (dw, dh, out16, out8)
}

fn downsample_rgba8_for_analysis(
    rgba8: &[u8],
    width: u32,
    height: u32,
    max_edge: u32,
) -> (u32, u32, Vec<u16>, Vec<u8>) {
    let (dw, dh) = scaled_dims(width, height, max_edge);
    let sw = width as usize;
    let sh = height as usize;
    let dw_u = dw as usize;
    let dh_u = dh as usize;
    let mut out16 = vec![0u16; dw_u * dh_u * 4];
    let mut out8 = vec![0u8; dw_u * dh_u * 3];

    for y in 0..dh_u {
        let sy0 = (y * sh) / dh_u;
        let sy1 = (((y + 1) * sh) / dh_u).max(sy0 + 1).min(sh);
        let step_y = ((sy1 - sy0) / 2).max(1);
        for x in 0..dw_u {
            let sx0 = (x * sw) / dw_u;
            let sx1 = (((x + 1) * sw) / dw_u).max(sx0 + 1).min(sw);
            let step_x = ((sx1 - sx0) / 2).max(1);
            let mut acc = [0u32; 3];
            let mut cnt = 0u32;
            let mut sy = sy0;
            while sy < sy1 {
                let mut sx = sx0;
                while sx < sx1 {
                    let i = (sy * sw + sx) * 4;
                    acc[0] += u32::from(rgba8[i]);
                    acc[1] += u32::from(rgba8[i + 1]);
                    acc[2] += u32::from(rgba8[i + 2]);
                    cnt += 1;
                    sx += step_x;
                }
                sy += step_y;
            }
            let r8 = (acc[0] / cnt.max(1)) as u8;
            let g8 = (acc[1] / cnt.max(1)) as u8;
            let b8 = (acc[2] / cnt.max(1)) as u8;
            let d4 = (y * dw_u + x) * 4;
            out16[d4] = u16::from(r8) * 257;
            out16[d4 + 1] = u16::from(g8) * 257;
            out16[d4 + 2] = u16::from(b8) * 257;
            out16[d4 + 3] = u16::MAX;
            let d3 = (y * dw_u + x) * 3;
            out8[d3] = r8;
            out8[d3 + 1] = g8;
            out8[d3 + 2] = b8;
        }
    }

    (dw, dh, out16, out8)
}

#[inline]
fn u16_to_u8(v: u16) -> u8 {
    ((u32::from(v) * 255 + 32_767) / 65_535) as u8
}
