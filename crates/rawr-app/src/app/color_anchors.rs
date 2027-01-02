//! A cached hover tile normally completes the pick immediately. If a click
//! lands on a cold tile, retry that same point without waiting on the GPU.
use super::{RawrApp, color_proof::sample_decoded_image_rgb_at_uv};
use crate::{canvas::CanvasAction, develop_panel::ActiveCanvasTool, i18n::tr};
use egui::Context;
use rawr_core::{ColorAnchor, MAX_COLOR_ANCHORS};
use rawr_gpu::{CompareMode, OverlayOptions, RawrGpuPipeline};
use std::{
    task::Poll,
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
pub(super) struct Pending {
    uv: [f32; 2],
    photo: u64,
    revision: u64,
    started: Instant,
}

impl RawrApp {
    pub(super) fn next_canvas_action(&mut self) -> Option<CanvasAction> {
        if let Some(action) = self.canvas.take_action() {
            self.pending_anchor = None;
            return Some(action);
        }
        let request = self.pending_anchor?;
        if self.canvas.tool != ActiveCanvasTool::ColorAnchorPicker
            || request.photo != self.photo_session_id
            || request.revision != self.compose_base_revision
            || self.gpu_dirty
            || self.any_modal_open()
        {
            self.pending_anchor = None;
            return None;
        }
        if request.started.elapsed() > Duration::from_secs(2) {
            self.pending_anchor = None;
            self.anchor_unavailable();
            return None;
        }
        Some(CanvasAction::PickColorAnchor { uv: request.uv })
    }

    fn anchor_unavailable(&mut self) {
        self.status_banner =
            Some(tr("Color sample unavailable. Try again when the preview is ready.").into());
    }

    pub(super) fn pick_color_anchor(&mut self, uv: [f32; 2], ctx: &Context) {
        let pending = self.pending_anchor.take();
        if self.recipe.color_anchors.len() >= MAX_COLOR_ANCHORS {
            self.status_banner = Some(tr("Remove an anchor before adding another.").into());
            return;
        }
        if self.canvas.compare != CompareMode::After
            || self.overlays != OverlayOptions::default()
            || (self.recipe.lens_blur.enabled && self.recipe.lens_blur.visualize_depth)
            || self
                .recipe
                .point_colors
                .iter()
                .any(|sw| sw.enabled && sw.visualize_range)
        {
            self.status_banner = Some(
                tr("Return to the edited photo and turn off overlays before sampling.").into(),
            );
            return;
        }
        let (aspect, rgb) = match self.sample_anchor(uv) {
            Poll::Pending => {
                self.pending_anchor = Some(pending.unwrap_or_else(|| Pending {
                    uv,
                    photo: self.photo_session_id,
                    revision: self.compose_base_revision,
                    started: Instant::now(),
                }));
                ctx.request_repaint_after(Duration::from_millis(5));
                return;
            }
            Poll::Ready(None) => return self.anchor_unavailable(),
            Poll::Ready(Some(pair)) => pair,
        };
        let Some(source_uv) = rawr_gpu::anchor_source_uv(&self.recipe.geometry, aspect, uv) else {
            self.status_banner = Some(tr("Choose a point inside the photo.").into());
            return;
        };
        let anchor = ColorAnchor::new(source_uv, rgb);
        if !anchor.is_valid() {
            return self.anchor_unavailable();
        }
        self.develop_state.selected_color_anchor = self.recipe.color_anchors.len();
        self.recipe.color_anchors.push(anchor);
        self.canvas.tool = ActiveCanvasTool::PanZoom;
        self.commit_with_label(tr("Add Color Anchor"));
        self.gpu_dirty = true;
    }

    fn sample_anchor(&mut self, uv: [f32; 2]) -> Poll<Option<(f32, [f32; 3])>> {
        let Some(image) = &self.decoded else {
            return Poll::Ready(None);
        };
        let Some(rs) = &self.render_state else {
            return Poll::Ready(
                sample_decoded_image_rgb_at_uv(image, uv)
                    .map(|rgb| (image.width as f32 / image.height.max(1) as f32, rgb)),
            );
        };
        // Never anchor an ungraded fallback after a failed GPU readback.
        if self.gpu_dirty {
            return Poll::Ready(None);
        }
        let renderer = rs.renderer.read();
        let Some(pipeline) = renderer.callback_resources.get::<RawrGpuPipeline>() else {
            return Poll::Ready(None);
        };
        let Some((w, h)) = pipeline.image_dimensions() else {
            return Poll::Ready(None);
        };
        pipeline
            .poll_anchor_rgb(&rs.device, &rs.queue, &mut self.tat_sample_cache, uv)
            .map(|sample| sample.map(|rgb| (w as f32 / h.max(1) as f32, rgb)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_anchor_expires_and_cannot_follow_a_tool_or_photo_change() {
        super::super::tests::test_app("stale_anchor", |app, _| {
            app.gpu_dirty = false;
            let request = Pending {
                uv: [0.2, 0.3],
                photo: app.photo_session_id,
                revision: app.compose_base_revision,
                started: Instant::now(),
            };
            app.canvas.tool = ActiveCanvasTool::ColorAnchorPicker;
            app.pending_anchor = Some(request);
            assert_eq!(
                app.next_canvas_action(),
                Some(CanvasAction::PickColorAnchor { uv: request.uv })
            );
            app.canvas.tool = ActiveCanvasTool::PanZoom;
            assert_eq!(app.next_canvas_action(), None);
            assert!(app.pending_anchor.is_none());
            app.canvas.tool = ActiveCanvasTool::ColorAnchorPicker;
            for stale in [
                Pending {
                    photo: request.photo + 1,
                    ..request
                },
                Pending {
                    revision: request.revision + 1,
                    ..request
                },
                Pending {
                    started: request.started - Duration::from_secs(3),
                    ..request
                },
            ] {
                app.pending_anchor = Some(stale);
                assert_eq!(app.next_canvas_action(), None);
                assert!(app.pending_anchor.is_none());
            }
            assert!(app.recipe.color_anchors.is_empty());
        });
    }
}
