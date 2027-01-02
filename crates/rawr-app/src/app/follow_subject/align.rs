//! Synchronized viewport alignment, exact 100% (1:1 physical pixel) projection,
//! and padded native detail-tile bounds math.

use super::types::{MatchState, ZoomMode};
use egui::{Pos2, Rect, Vec2, pos2, vec2};

/// Resolved mapping between screen coordinates (egui points), normalized UV `[0..1]`,
/// and full-resolution native pixels for one comparison pane.
#[derive(Debug, Clone, Copy)]
pub(super) struct FrameViewport {
    /// Visible pane rectangle in egui points.
    pub pane_rect: Rect,
    /// Full image destination rectangle in egui points (may extend outside `pane_rect`).
    pub image_rect: Rect,
    /// Full native image dimensions in pixels.
    pub full_dims: [u32; 2],
    /// Effective scale in egui points per native source pixel.
    pub pts_per_src_px: f32,
    /// Effective native pixel magnification (`1.0` == 1 native px per physical display px).
    pub effective_pixel_zoom: f32,
    /// Scale factor applied when converting synced reference-pixel pan to this frame's pixels.
    pub pan_scale: f32,
}

/// Inputs for computing one frame's synchronized viewport transform.
#[derive(Debug, Clone, Copy)]
pub(super) struct ViewportInputs<'a> {
    pub pane_rect: Rect,
    pub full_dims: [u32; 2],
    pub match_state: &'a MatchState,
    pub ref_feature_px: f32,
    pub zoom_mode: ZoomMode,
    pub pan_px: [f32; 2],
    pub manual_nudge_px: [f32; 2],
    pub match_scale: bool,
    pub pixels_per_point: f32,
}

impl FrameViewport {
    /// Maps a normalized UV `[0..1]` coordinate into egui screen points.
    pub(super) fn uv_to_screen(&self, uv: [f32; 2]) -> Pos2 {
        pos2(
            self.image_rect.left() + uv[0] * self.image_rect.width(),
            self.image_rect.top() + uv[1] * self.image_rect.height(),
        )
    }

    /// Maps an egui screen point into normalized UV `[0..1]` (returns `None` outside image).
    pub(super) fn screen_to_uv(&self, pos: Pos2) -> Option<[f32; 2]> {
        if self.image_rect.width() <= 1e-4 || self.image_rect.height() <= 1e-4 {
            return None;
        }
        let u = (pos.x - self.image_rect.left()) / self.image_rect.width();
        let v = (pos.y - self.image_rect.top()) / self.image_rect.height();
        if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
            Some([u, v])
        } else {
            None
        }
    }

    /// Screen rectangle corresponding to a normalized UV box `[u0, v0, u1, v1]`.
    pub(super) fn uv_box_to_screen(&self, box_uv: [f32; 4]) -> Rect {
        Rect::from_min_max(
            self.uv_to_screen([box_uv[0], box_uv[1]]),
            self.uv_to_screen([box_uv[2], box_uv[3]]),
        )
    }

    /// Screen rectangle corresponding to a native pixel sub-rectangle `[x0, y0, x1, y1]`.
    pub(super) fn pixel_rect_to_screen(&self, rect_px: [u32; 4]) -> Rect {
        let fw = self.full_dims[0].max(1) as f32;
        let fh = self.full_dims[1].max(1) as f32;
        self.uv_box_to_screen([
            rect_px[0] as f32 / fw,
            rect_px[1] as f32 / fh,
            rect_px[2] as f32 / fw,
            rect_px[3] as f32 / fh,
        ])
    }

    /// Visible native pixel rectangle `[x0, y0, x1, y1]` intersecting `pane_rect`.
    pub(super) fn visible_native_rect_px(&self) -> Option<[u32; 4]> {
        let clipped = self.image_rect.intersect(self.pane_rect);
        if clipped.width() <= 0.5 || clipped.height() <= 0.5 {
            return None;
        }
        let fw = self.full_dims[0];
        let fh = self.full_dims[1];
        if fw == 0 || fh == 0 {
            return None;
        }
        let u0 =
            ((clipped.left() - self.image_rect.left()) / self.image_rect.width()).clamp(0.0, 1.0);
        let v0 =
            ((clipped.top() - self.image_rect.top()) / self.image_rect.height()).clamp(0.0, 1.0);
        let u1 =
            ((clipped.right() - self.image_rect.left()) / self.image_rect.width()).clamp(0.0, 1.0);
        let v1 =
            ((clipped.bottom() - self.image_rect.top()) / self.image_rect.height()).clamp(0.0, 1.0);

        let x0 = (u0 * fw as f32).floor() as u32;
        let y0 = (v0 * fh as f32).floor() as u32;
        let x1 = ((u1 * fw as f32).ceil() as u32).clamp(x0.saturating_add(1), fw);
        let y1 = ((v1 * fh as f32).ceil() as u32).clamp(y0.saturating_add(1), fh);
        Some([
            x0.min(fw.saturating_sub(1)),
            y0.min(fh.saturating_sub(1)),
            x1,
            y1,
        ])
    }

    /// True when the displayed scale demands sharper pixels than the analysis preview provides.
    pub(super) fn needs_native_tile(&self, preview_dims: [u32; 2], pixels_per_point: f32) -> bool {
        if self.full_dims[0] == 0
            || self.full_dims[1] == 0
            || preview_dims[0] == 0
            || preview_dims[1] == 0
        {
            return false;
        }
        if preview_dims[0] >= self.full_dims[0] && preview_dims[1] >= self.full_dims[1] {
            return false;
        }
        let preview_scale = preview_dims[0] as f32 / self.full_dims[0] as f32;
        let displayed_px_per_src = self.pts_per_src_px * pixels_per_point.max(0.5);
        displayed_px_per_src > preview_scale * 1.08
    }

    /// Computes a bounded padded native tile rectangle centered on the visible region.
    pub(super) fn desired_tile_rect_px(&self, tile_edge: u32) -> Option<[u32; 4]> {
        let vis = self.visible_native_rect_px()?;
        let fw = self.full_dims[0];
        let fh = self.full_dims[1];
        let edge = tile_edge.max(64);

        let vis_w = vis[2].saturating_sub(vis[0]);
        let vis_h = vis[3].saturating_sub(vis[1]);
        let req_w = vis_w.clamp(edge, edge.saturating_mul(2)).min(fw);
        let req_h = vis_h.clamp(edge, edge.saturating_mul(2)).min(fh);
        // Keep tile pixel count strictly capped at `edge * edge` (e.g. 768x768).
        let max_pixels = u64::from(edge) * u64::from(edge);
        let (tile_w, tile_h) = if u64::from(req_w) * u64::from(req_h) > max_pixels {
            let aspect = req_w as f32 / req_h.max(1) as f32;
            let h = ((max_pixels as f32 / aspect).sqrt().floor() as u32).clamp(64, fh);
            let w = ((h as f32 * aspect).floor() as u32).clamp(64, fw);
            (w, h)
        } else {
            (req_w, req_h)
        };

        let cx = (u64::from(vis[0]) + u64::from(vis[2])) / 2;
        let cy = (u64::from(vis[1]) + u64::from(vis[3])) / 2;
        let half_w = u64::from(tile_w / 2);
        let half_h = u64::from(tile_h / 2);
        let x0 = cx
            .saturating_sub(half_w)
            .min(u64::from(fw.saturating_sub(tile_w))) as u32;
        let y0 = cy
            .saturating_sub(half_h)
            .min(u64::from(fh.saturating_sub(tile_h))) as u32;
        Some([x0, y0, (x0 + tile_w).min(fw), (y0 + tile_h).min(fh)])
    }
}

/// Computes characteristic feature size in native pixels for a match state.
pub(super) fn feature_size_px(full_dims: [u32; 2], feature_uv: [f32; 2]) -> f32 {
    let fw = (feature_uv[0] * full_dims[0].max(1) as f32).max(1.0);
    let fh = (feature_uv[1] * full_dims[1].max(1) as f32).max(1.0);
    (fw * fh).sqrt()
}

/// Computes the synchronized viewport transform for one comparison frame.
pub(super) fn compute_viewport(inp: ViewportInputs<'_>) -> FrameViewport {
    let fw = inp.full_dims[0].max(1) as f32;
    let fh = inp.full_dims[1].max(1) as f32;
    let ppp = inp.pixels_per_point.max(0.5);
    let pane = inp.pane_rect;
    let inner = pane.shrink(2.0);
    let fit_scale = (inner.width() / fw).min(inner.height() / fh).max(1e-4);

    let aligned_anchor = inp.match_state.anchor_uv();
    let aligned_feature = inp.match_state.feature_uv();

    // Unmatched frames fall back cleanly to Fit Frame so the user can inspect and manually pick.
    if aligned_anchor.is_none() || matches!(inp.zoom_mode, ZoomMode::FitFrame) {
        let size = vec2(fw * fit_scale, fh * fit_scale);
        let image_rect = Rect::from_center_size(pane.center(), size);
        return FrameViewport {
            pane_rect: pane,
            image_rect,
            full_dims: inp.full_dims,
            pts_per_src_px: fit_scale,
            effective_pixel_zoom: fit_scale * ppp,
            pan_scale: 1.0,
        };
    }

    let anchor_uv = aligned_anchor.unwrap_or([0.5, 0.5]);
    let feature_uv = aligned_feature.unwrap_or([0.2, 0.2]);
    let this_feature_px = feature_size_px(inp.full_dims, feature_uv).max(8.0);
    let ref_feature_px = inp.ref_feature_px.max(8.0);
    let fitted_ratio = inp.match_state.scale_ratio();
    let box_ratio = (this_feature_px / ref_feature_px).clamp(0.4, 2.5);
    let relative_feature_scale = if (fitted_ratio - 1.0).abs() > 0.01 {
        fitted_ratio.clamp(0.4, 2.5)
    } else {
        box_ratio
    };

    let (pts_per_src_px, pan_scale) = match inp.zoom_mode {
        ZoomMode::FitFrame => (fit_scale, 1.0),
        ZoomMode::FitSubject => {
            // Frame the tracked subject/detail so it fills ~42% of the shorter pane edge,
            // bounded between fit-frame and 400% native pixels.
            let target_pts = (pane.width().min(pane.height()) * 0.42).max(48.0);
            let desired = if inp.match_scale {
                target_pts / this_feature_px
            } else {
                target_pts / ref_feature_px
            };
            let clamped = desired.clamp(fit_scale, 4.0 / ppp);
            let p_scale = if inp.match_scale {
                relative_feature_scale
            } else {
                1.0
            };
            (clamped, p_scale)
        }
        ZoomMode::Exact(zoom) => {
            // At `Exact(1.0)`, 1 native pixel == 1 physical screen pixel (`1.0 / ppp` egui pts).
            // Optional `match_scale` scales candidate frames to equalize subject pixel size
            // unless exact 1:1 parity (`match_scale == false`) is requested.
            let z = zoom.clamp(0.1, 8.0);
            let base = z / ppp;
            if inp.match_scale && !matches!(inp.match_state, MatchState::Reference { .. }) {
                let s = (base / relative_feature_scale).clamp(fit_scale * 0.5, 8.0 / ppp);
                (s, relative_feature_scale)
            } else {
                (base, 1.0)
            }
        }
    };

    let center_px_x = anchor_uv[0] * fw + inp.pan_px[0] * pan_scale + inp.manual_nudge_px[0];
    let center_px_y = anchor_uv[1] * fh + inp.pan_px[1] * pan_scale + inp.manual_nudge_px[1];

    let img_w = fw * pts_per_src_px;
    let img_h = fh * pts_per_src_px;
    let left = pane.center().x - center_px_x * pts_per_src_px;
    let top = pane.center().y - center_px_y * pts_per_src_px;
    let image_rect = Rect::from_min_size(pos2(left, top), vec2(img_w, img_h));

    FrameViewport {
        pane_rect: pane,
        image_rect,
        full_dims: inp.full_dims,
        pts_per_src_px,
        effective_pixel_zoom: pts_per_src_px * ppp,
        pan_scale,
    }
}

/// Converts a pointer drag delta (in egui points) into a synced reference-pixel pan delta.
pub(super) fn synced_pan_delta_px(drag_pts: Vec2, viewport: &FrameViewport) -> [f32; 2] {
    let denom = (viewport.pts_per_src_px * viewport.pan_scale).max(1e-5);
    [-drag_pts.x / denom, -drag_pts.y / denom]
}

/// Converts a pointer drag delta (in egui points) into a single-frame manual nudge delta (native px).
pub(super) fn manual_nudge_delta_px(drag_pts: Vec2, viewport: &FrameViewport) -> [f32; 2] {
    let denom = viewport.pts_per_src_px.max(1e-5);
    [-drag_pts.x / denom, -drag_pts.y / denom]
}

/// Clamps synced pan offsets to a generous range around the reference frame dimensions.
pub(super) fn clamp_pan_px(pan: [f32; 2], ref_dims: [u32; 2]) -> [f32; 2] {
    let max_x = (ref_dims[0].max(256) as f32) * 1.1;
    let max_y = (ref_dims[1].max(256) as f32) * 1.1;
    [pan[0].clamp(-max_x, max_x), pan[1].clamp(-max_y, max_y)]
}
