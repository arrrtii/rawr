use super::canvas_overlays::{RULER_THICKNESS, paint_checkerboard};
use super::{ComposeTool, ComposeWorkspaceState};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align2, Color32, CornerRadius, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, pos2,
    vec2,
};
use rawr_core::LayerTransform;

pub(super) const UV_FULL: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));

impl ComposeWorkspaceState {
    pub(super) fn render_center_canvas(
        &mut self,
        ctx: &egui::Context,
        ui: &mut Ui,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) {
        let full_avail = ui.available_rect_before_wrap();
        let canvas_avail = if self.show_rulers {
            Rect::from_min_max(
                pos2(
                    full_avail.left() + RULER_THICKNESS,
                    full_avail.top() + RULER_THICKNESS,
                ),
                full_avail.max,
            )
        } else {
            full_avail
        };

        let response = ui.allocate_rect(full_avail, Sense::click_and_drag());
        let painter = ui.painter_at(full_avail);

        if self.base_width == 0 || self.base_height == 0 || self.preview_tex.is_none() {
            painter.text(
                full_avail.center(),
                Align2::CENTER_CENTER,
                tr("Open a photo in Library or Develop to launch Compose Studio"),
                FontId::proportional(13.0),
                theme::TEXT_MUTED,
            );
            return;
        }

        // Cursor-anchored wheel zoom & middle-drag / Space-drag pan
        let space_down = ctx.input(|i| i.key_down(Key::Space));
        if response.hovered() {
            let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.5 {
                let old_zoom = self.zoom;
                let factor = (1.0 + scroll * 0.0025).clamp(0.75, 1.35);
                let new_zoom = (old_zoom * factor).clamp(0.15, 16.0);
                if let Some(cursor) = response.hover_pos()
                    && (new_zoom - old_zoom).abs() > 1e-6
                {
                    let ratio = new_zoom / old_zoom;
                    let rel = cursor - canvas_avail.center();
                    self.pan = rel - (rel - self.pan) * ratio;
                }
                self.zoom = new_zoom;
            }
        }
        let middle_drag = response.dragged_by(egui::PointerButton::Middle);
        if middle_drag || (space_down && response.dragged_by(egui::PointerButton::Primary)) {
            self.pan += response.drag_delta();
        }

        // Compute aspect-fit image rect inside `canvas_avail`
        let img_rect = self.compute_image_rect(canvas_avail);

        // Clicking rulers adds guides cleanly
        if self.show_rulers
            && response.clicked_by(egui::PointerButton::Primary)
            && let Some(pos) = response.interact_pointer_pos()
        {
            let top_ruler = Rect::from_min_max(
                pos2(full_avail.left() + RULER_THICKNESS, full_avail.top()),
                pos2(full_avail.right(), full_avail.top() + RULER_THICKNESS),
            );
            let left_ruler = Rect::from_min_max(
                pos2(full_avail.left(), full_avail.top() + RULER_THICKNESS),
                pos2(full_avail.left() + RULER_THICKNESS, full_avail.bottom()),
            );
            if top_ruler.contains(pos) {
                let u = self.pointer_screen_to_base_uv(pos, img_rect)[0];
                self.commit_pending_undo();
                self.doc.canvas.guides_v.push(u);
                self.push_history_entry(tr("Add Vertical Guide"));
                return;
            }
            if left_ruler.contains(pos) {
                let v = self.pointer_screen_to_base_uv(pos, img_rect)[1];
                self.commit_pending_undo();
                self.doc.canvas.guides_h.push(v);
                self.push_history_entry(tr("Add Horizontal Guide"));
                return;
            }
        }

        // Draw studio transparency checkerboard matte behind image
        let canvas_painter = ui.painter_at(canvas_avail);
        paint_checkerboard(&canvas_painter, img_rect, 12.0);

        // Draw composited texture
        if let Some(tex) = &self.preview_tex {
            canvas_painter.image(tex.id(), img_rect, UV_FULL, Color32::WHITE);
        }

        // Quick Mask ruby-red overlay
        if self.quick_mask_mode
            && let Some(qm_tex) = &self.quick_mask_tex
        {
            canvas_painter.image(qm_tex.id(), img_rect, UV_FULL, Color32::WHITE);
        }

        canvas_painter.rect_stroke(
            img_rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
            StrokeKind::Outside,
        );

        // Process interactive tool mouse events when not panning
        if !space_down && !middle_drag {
            self.handle_canvas_tool_interaction(ctx, &response, img_rect, canvas_avail, gpu);
        }

        // Draw crisp vector canvas overlays
        self.paint_canvas_overlays(ctx, &canvas_painter, &response, img_rect);

        // Draw rulers on top of canvas edges
        if self.show_rulers {
            self.paint_rulers(&painter, full_avail, img_rect);
        }

        // Bottom-left HUD status pill
        let (cw, ch) = self.composite_dims();
        let true_pct = (img_rect.width() / cw.max(1) as f32) * 100.0;
        let hud_text = self.status_note.clone().unwrap_or_else(|| {
            let mode_tag = if self.show_before_raw {
                tr("BEFORE RAW")
            } else if self.quick_mask_mode {
                tr("QUICK MASK")
            } else if self.edit_mask_mode {
                tr("EDIT MASK")
            } else {
                tr(self.active_tool.label())
            };
            format!("{mode_tag} | {cw}x{ch} | {true_pct:.0}%")
        });
        let hud_pos = pos2(canvas_avail.left() + 8.0, canvas_avail.bottom() - 22.0);
        let galley =
            painter.layout_no_wrap(hud_text, FontId::proportional(10.5), theme::TEXT_PRIMARY);
        let hud_rect = Rect::from_min_size(hud_pos, galley.size() + vec2(12.0, 6.0));
        painter.rect_filled(
            hud_rect,
            CornerRadius::same(2),
            Color32::from_rgba_unmultiplied(20, 20, 20, 195),
        );
        painter.galley(hud_rect.min + vec2(6.0, 3.0), galley, theme::TEXT_PRIMARY);
    }

    fn compute_image_rect(&mut self, avail: Rect) -> Rect {
        let pad = 16.0;
        let max_w = (avail.width() - 2.0 * pad).max(32.0);
        let max_h = (avail.height() - 2.0 * pad).max(32.0);
        let (cw, ch) = self.composite_dims();
        let aspect = cw.max(1) as f32 / ch.max(1) as f32;
        let (fit_w, fit_h) = if max_w / max_h > aspect {
            (max_h * aspect, max_h)
        } else {
            (max_w, max_w / aspect)
        };
        self.last_fit_width = fit_w.max(1.0);
        let size = vec2(fit_w * self.zoom, fit_h * self.zoom);
        Rect::from_center_size(avail.center() + self.pan, size)
    }

    pub(super) fn screen_to_uv(pos: Pos2, img_rect: Rect) -> [f32; 2] {
        [
            ((pos.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.0, 1.0),
            ((pos.y - img_rect.top()) / img_rect.height().max(1.0)).clamp(0.0, 1.0),
        ]
    }

    fn screen_to_uv_unclamped(pos: Pos2, img_rect: Rect) -> [f32; 2] {
        [
            (pos.x - img_rect.left()) / img_rect.width().max(1.0),
            (pos.y - img_rect.top()) / img_rect.height().max(1.0),
        ]
    }

    pub(super) fn uv_to_screen(uv: [f32; 2], img_rect: Rect) -> Pos2 {
        pos2(
            img_rect.left() + uv[0] * img_rect.width(),
            img_rect.top() + uv[1] * img_rect.height(),
        )
    }

    pub(super) fn canvas_view_is_cropped(&self) -> bool {
        !self.show_before_raw
            && self.active_tool != ComposeTool::Crop
            && self.doc.canvas.has_geometry_transform()
    }

    pub(super) fn pointer_screen_to_base_uv(&self, pos: Pos2, img_rect: Rect) -> [f32; 2] {
        let raw_uv = Self::screen_to_uv(pos, img_rect);
        if self.canvas_view_is_cropped() {
            let base = rawr_gpu::cropped_uv_to_base_uv(
                raw_uv,
                self.base_width,
                self.base_height,
                &self.doc.canvas,
            );
            [base[0].clamp(0.0, 1.0), base[1].clamp(0.0, 1.0)]
        } else {
            raw_uv
        }
    }

    pub(super) fn pointer_screen_to_base_uv_unclamped(
        &self,
        pos: Pos2,
        img_rect: Rect,
    ) -> [f32; 2] {
        let raw_uv = Self::screen_to_uv_unclamped(pos, img_rect);
        if self.canvas_view_is_cropped() {
            rawr_gpu::cropped_uv_to_base_uv(
                raw_uv,
                self.base_width,
                self.base_height,
                &self.doc.canvas,
            )
        } else {
            raw_uv
        }
    }

    pub(super) fn base_uv_to_screen(&self, base_uv: [f32; 2], img_rect: Rect) -> Pos2 {
        let disp_uv = if self.canvas_view_is_cropped() {
            rawr_gpu::base_uv_to_cropped_uv(
                base_uv,
                self.base_width,
                self.base_height,
                &self.doc.canvas,
            )
        } else {
            base_uv
        };
        Self::uv_to_screen(disp_uv, img_rect)
    }

    pub(super) fn transform_screen_corners_for_view(
        &self,
        xf: &LayerTransform,
        img_rect: Rect,
    ) -> [Pos2; 4] {
        [
            self.base_uv_to_screen(xf.forward_map_uv([0.0, 0.0]), img_rect),
            self.base_uv_to_screen(xf.forward_map_uv([1.0, 0.0]), img_rect),
            self.base_uv_to_screen(xf.forward_map_uv([1.0, 1.0]), img_rect),
            self.base_uv_to_screen(xf.forward_map_uv([0.0, 1.0]), img_rect),
        ]
    }
}
