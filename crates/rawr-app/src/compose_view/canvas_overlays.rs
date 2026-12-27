use super::canvas_gestures::compute_marquee_rect_uv;
use super::canvas_transform::{transform_rotate_handle_pos, transform_screen_edges};
use super::{ComposeTool, ComposeWorkspaceState};
use crate::theme;
use egui::{
    Align2, Color32, CornerRadius, FontId, Pos2, Rect, Shape, Stroke, StrokeKind, pos2, vec2,
};
use rawr_core::ComposeLayerKind;

pub(super) const RULER_THICKNESS: f32 = 16.0;
const CHECKER_DARK: Color32 = Color32::from_rgb(40, 40, 40);
const CHECKER_LIGHT: Color32 = Color32::from_rgb(50, 50, 50);

impl ComposeWorkspaceState {
    pub(super) fn paint_rulers(&self, painter: &egui::Painter, full_avail: Rect, img_rect: Rect) {
        let (cw, ch) = self.composite_dims();
        let bg = theme::BG_TOPBAR;
        let tick_col = theme::TEXT_MUTED;

        // Top horizontal ruler
        let top_rect = Rect::from_min_max(
            pos2(full_avail.left() + RULER_THICKNESS, full_avail.top()),
            pos2(full_avail.right(), full_avail.top() + RULER_THICKNESS),
        );
        painter.rect_filled(top_rect, CornerRadius::ZERO, bg);
        painter.line_segment(
            [top_rect.left_bottom(), top_rect.right_bottom()],
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
        );

        // Left vertical ruler
        let left_rect = Rect::from_min_max(
            pos2(full_avail.left(), full_avail.top() + RULER_THICKNESS),
            pos2(full_avail.left() + RULER_THICKNESS, full_avail.bottom()),
        );
        painter.rect_filled(left_rect, CornerRadius::ZERO, bg);
        painter.line_segment(
            [left_rect.right_top(), left_rect.right_bottom()],
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
        );

        // Top-left corner square
        let corner = Rect::from_min_size(full_avail.min, vec2(RULER_THICKNESS, RULER_THICKNESS));
        painter.rect_filled(corner, CornerRadius::ZERO, theme::BG_PANEL);

        let px_per_img_px_x = img_rect.width() / cw.max(1) as f32;
        let step_x = nice_ruler_step(60.0 / px_per_img_px_x.max(1e-3));
        let mut x_px = 0.0_f32;
        while x_px <= cw as f32 {
            let sx = img_rect.left() + (x_px / cw.max(1) as f32) * img_rect.width();
            if sx >= top_rect.left() && sx <= top_rect.right() {
                painter.line_segment(
                    [
                        pos2(sx, top_rect.bottom() - 6.0),
                        pos2(sx, top_rect.bottom()),
                    ],
                    Stroke::new(1.0, tick_col),
                );
                painter.text(
                    pos2(sx + 2.0, top_rect.top() + 1.0),
                    Align2::LEFT_TOP,
                    format!("{:.0}", x_px),
                    FontId::monospace(8.5),
                    tick_col,
                );
            }
            x_px += step_x;
        }

        let px_per_img_px_y = img_rect.height() / ch.max(1) as f32;
        let step_y = nice_ruler_step(60.0 / px_per_img_px_y.max(1e-3));
        let mut y_px = 0.0_f32;
        while y_px <= ch as f32 {
            let sy = img_rect.top() + (y_px / ch.max(1) as f32) * img_rect.height();
            if sy >= left_rect.top() && sy <= left_rect.bottom() {
                painter.line_segment(
                    [
                        pos2(left_rect.right() - 6.0, sy),
                        pos2(left_rect.right(), sy),
                    ],
                    Stroke::new(1.0, tick_col),
                );
            }
            y_px += step_y;
        }
    }

    pub(super) fn paint_canvas_overlays(
        &self,
        ctx: &egui::Context,
        painter: &egui::Painter,
        response: &egui::Response,
        img_rect: Rect,
    ) {
        // 0. User guides & active smart-snap alignment lines
        let guide_painter = painter.with_clip_rect(img_rect);
        if self.show_rulers {
            let guide_stroke = Stroke::new(1.0, Color32::from_rgb(0, 200, 230));
            for &v in &self.doc.canvas.guides_h {
                let p0 = self.base_uv_to_screen([0.0, v], img_rect);
                let p1 = self.base_uv_to_screen([1.0, v], img_rect);
                guide_painter.line_segment([p0, p1], guide_stroke);
            }
            for &u in &self.doc.canvas.guides_v {
                let p0 = self.base_uv_to_screen([u, 0.0], img_rect);
                let p1 = self.base_uv_to_screen([u, 1.0], img_rect);
                guide_painter.line_segment([p0, p1], guide_stroke);
            }
        }
        let snap_stroke = Stroke::new(1.2, Color32::from_rgb(60, 240, 255));
        for &v in &self.snap_lines_h {
            let p0 = self.base_uv_to_screen([0.0, v], img_rect);
            let p1 = self.base_uv_to_screen([1.0, v], img_rect);
            guide_painter.line_segment([p0, p1], snap_stroke);
        }
        for &u in &self.snap_lines_v {
            let p0 = self.base_uv_to_screen([u, 0.0], img_rect);
            let p1 = self.base_uv_to_screen([u, 1.0], img_rect);
            guide_painter.line_segment([p0, p1], snap_stroke);
        }

        // 1. Liquify freeze overlay (per-layer or base)
        if self.active_tool == ComposeTool::Liquify
            && self.show_freeze_overlay
            && let Some(idx) = self.selected_layer_index()
        {
            let xform = self.doc.layers[idx].transform;
            let mesh_opt = if matches!(self.doc.layers[idx].kind, ComposeLayerKind::SmartRawBase) {
                Some(&self.doc.liquify)
            } else {
                self.doc.layers[idx].liquify.as_ref()
            };
            if let Some(mesh) = mesh_opt {
                let gw = mesh.grid_w as usize;
                let gh = mesh.grid_h as usize;
                if gw >= 2 && gh >= 2 && mesh.freeze.len() == gw * gh {
                    let p00 = self.base_uv_to_screen(xform.forward_map_uv([0.0, 0.0]), img_rect);
                    let p10 = self.base_uv_to_screen(xform.forward_map_uv([1.0, 0.0]), img_rect);
                    let p01 = self.base_uv_to_screen(xform.forward_map_uv([0.0, 1.0]), img_rect);
                    let cell_w = (p00.distance(p10) / (gw - 1) as f32).max(1.0);
                    let cell_h = (p00.distance(p01) / (gh - 1) as f32).max(1.0);
                    for gy in 0..gh {
                        for gx in 0..gw {
                            let f = mesh.freeze[gy * gw + gx];
                            if f > 0.05 {
                                let uv = xform.forward_map_uv([
                                    gx as f32 / (gw - 1) as f32,
                                    gy as f32 / (gh - 1) as f32,
                                ]);
                                let c = self.base_uv_to_screen(uv, img_rect);
                                let r = Rect::from_center_size(c, vec2(cell_w, cell_h));
                                guide_painter.rect_filled(
                                    r,
                                    CornerRadius::ZERO,
                                    Color32::from_rgba_unmultiplied(220, 50, 50, (f * 110.0) as u8),
                                );
                            }
                        }
                    }
                }
            }
        }

        // 2. Interactive Free Transform handles on MoveTransform tool
        if self.active_tool == ComposeTool::MoveTransform
            && let Some(idx) = self.selected_layer_index()
            && !self.doc.layers[idx].locked
            && !matches!(
                self.doc.layers[idx].kind,
                ComposeLayerKind::Adjustment(_) | ComposeLayerKind::Group { .. }
            )
            && (idx > 0 || !self.doc.layers[idx].transform.is_identity())
        {
            let xf = self.doc.layers[idx].transform;
            let corners = self.transform_screen_corners_for_view(&xf, img_rect);
            let mut outline = corners.to_vec();
            outline.push(corners[0]);
            let box_col = Color32::from_rgb(130, 195, 255);
            painter.add(Shape::line(outline, Stroke::new(1.2, box_col)));

            let edges = transform_screen_edges(&corners);
            let rot_pt = transform_rotate_handle_pos(&corners);
            // Rotation stem & circle handle
            painter.line_segment([edges[0], rot_pt], Stroke::new(1.2, box_col));
            painter.circle_filled(rot_pt, 4.5, Color32::WHITE);
            painter.circle_stroke(rot_pt, 4.5, Stroke::new(1.2, box_col));

            // 4 corner handles + 4 edge midpoint handles
            for &p in corners.iter().chain(edges.iter()) {
                let r = Rect::from_center_size(p, vec2(7.0, 7.0));
                painter.rect_filled(r, CornerRadius::ZERO, Color32::WHITE);
                painter.rect_stroke(
                    r,
                    CornerRadius::ZERO,
                    Stroke::new(1.0, box_col),
                    StrokeKind::Outside,
                );
            }

            // Live W/H/Angle HUD readout near transform box while dragging
            if self.active_transform_handle.is_some() {
                let hud = format!(
                    "W:{:.0}% H:{:.0}% R:{:.1}d",
                    xf.scale[0] * 100.0,
                    xf.scale[1] * 100.0,
                    xf.rotation_deg
                );
                let hud_pos = rot_pt + vec2(12.0, -8.0);
                let g = painter.layout_no_wrap(hud, FontId::monospace(10.0), Color32::WHITE);
                let bg_r = Rect::from_min_size(hud_pos, g.size() + vec2(8.0, 4.0));
                painter.rect_filled(
                    bg_r,
                    CornerRadius::same(2),
                    Color32::from_rgba_unmultiplied(18, 18, 22, 220),
                );
                painter.galley(bg_r.min + vec2(4.0, 2.0), g, Color32::WHITE);
            }
        }

        // 3. Animated Marching Ants selection outline
        if !self.selection_boundary_uv.is_empty() {
            let phase = (ctx.input(|i| i.time) * 6.0).floor() as usize;
            let clip_rect = img_rect.expand(2.0);
            for &uv in &self.selection_boundary_uv {
                let p = self.base_uv_to_screen(uv, img_rect);
                if !clip_rect.contains(p) {
                    continue;
                }
                let cell =
                    ((p.x * 0.25).floor() as isize + (p.y * 0.25).floor() as isize).unsigned_abs();
                let col = if (cell + phase) % 4 < 2 {
                    Color32::WHITE
                } else {
                    Color32::BLACK
                };
                painter.rect_filled(
                    Rect::from_center_size(p, vec2(2.0, 2.0)),
                    CornerRadius::ZERO,
                    col,
                );
            }
        }

        // 4. Active Marquee drag preview
        if let (Some(a), Some(b)) = (self.marquee_drag_start_uv, self.marquee_drag_current_uv) {
            let shift = ctx.input(|i| i.modifiers.shift);
            let alt = ctx.input(|i| i.modifiers.alt);
            let [x0, y0, x1, y1] = compute_marquee_rect_uv(a, b, shift, alt, self.base_dims());
            let stroke = Stroke::new(1.3, Color32::WHITE);
            let rotated_view =
                self.canvas_view_is_cropped() && self.doc.canvas.straighten_deg.abs() > 1e-4;
            if self.marquee_ellipse {
                if rotated_view {
                    let cx = 0.5 * (x0 + x1);
                    let cy = 0.5 * (y0 + y1);
                    let rx = 0.5 * (x1 - x0);
                    let ry = 0.5 * (y1 - y0);
                    let pts: Vec<Pos2> = (0..=48)
                        .map(|i| {
                            let ang = (i as f32 / 48.0) * std::f32::consts::TAU;
                            self.base_uv_to_screen(
                                [cx + rx * ang.cos(), cy + ry * ang.sin()],
                                img_rect,
                            )
                        })
                        .collect();
                    painter.add(Shape::line(pts, stroke));
                } else {
                    let r = Rect::from_min_max(
                        self.base_uv_to_screen([x0, y0], img_rect),
                        self.base_uv_to_screen([x1, y1], img_rect),
                    );
                    paint_ellipse_outline(painter, r, stroke);
                }
            } else if rotated_view {
                let pts = vec![
                    self.base_uv_to_screen([x0, y0], img_rect),
                    self.base_uv_to_screen([x1, y0], img_rect),
                    self.base_uv_to_screen([x1, y1], img_rect),
                    self.base_uv_to_screen([x0, y1], img_rect),
                    self.base_uv_to_screen([x0, y0], img_rect),
                ];
                painter.add(Shape::line(pts, stroke));
            } else {
                let r = Rect::from_min_max(
                    self.base_uv_to_screen([x0, y0], img_rect),
                    self.base_uv_to_screen([x1, y1], img_rect),
                );
                painter.rect_stroke(r, CornerRadius::ZERO, stroke, StrokeKind::Outside);
            }
        }

        // 5. Active freehand lasso path
        if self.active_lasso.len() >= 2 {
            let pts: Vec<Pos2> = self
                .active_lasso
                .iter()
                .map(|&uv| self.base_uv_to_screen(uv, img_rect))
                .collect();
            painter.add(Shape::line(pts, Stroke::new(1.5, Color32::WHITE)));
        }

        // 6. Active Polygonal Lasso vertices + rubber-band segment
        if !self.active_poly_lasso.is_empty() {
            let pts: Vec<Pos2> = self
                .active_poly_lasso
                .iter()
                .map(|&uv| self.base_uv_to_screen(uv, img_rect))
                .collect();
            if pts.len() >= 2 {
                painter.add(Shape::line(pts.clone(), Stroke::new(1.4, Color32::WHITE)));
            }
            if let (Some(&last), Some(hover)) = (pts.last(), response.hover_pos()) {
                painter.line_segment(
                    [last, hover],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 170)),
                );
            }
            for (i, &p) in pts.iter().enumerate() {
                let r = if i == 0 && pts.len() >= 3 { 4.5 } else { 3.0 };
                painter.circle_filled(p, r, Color32::WHITE);
            }
        }

        // 7. Gradient drag vector preview
        if let (Some(a), Some(b)) = (self.gradient_drag_start_uv, self.gradient_drag_current_uv) {
            let pa = self.base_uv_to_screen(a, img_rect);
            let pb = self.base_uv_to_screen(b, img_rect);
            painter.line_segment([pa, pb], Stroke::new(1.5, Color32::from_rgb(245, 210, 80)));
            painter.circle_filled(pa, 4.0, Color32::WHITE);
            painter.circle_stroke(pb, 4.5, Stroke::new(1.5, Color32::from_rgb(245, 210, 80)));
        }

        // 8. Active Pen Bezier Path preview (sampled curve + anchors + tangent handles)
        if !self.active_pen_path.anchors.is_empty() {
            let poly = self.active_pen_path.sample_polyline(12);
            if poly.len() >= 2 {
                let pts: Vec<Pos2> = poly
                    .iter()
                    .map(|&uv| self.base_uv_to_screen(uv, img_rect))
                    .collect();
                painter.add(Shape::line(
                    pts,
                    Stroke::new(1.5, Color32::from_rgb(95, 215, 255)),
                ));
            }
            for anchor in &self.active_pen_path.anchors {
                let p = self.base_uv_to_screen(anchor.pos_uv, img_rect);
                let pin = self.base_uv_to_screen(anchor.in_handle_uv, img_rect);
                let pout = self.base_uv_to_screen(anchor.out_handle_uv, img_rect);
                let h_stroke = Stroke::new(1.0, Color32::from_rgb(240, 180, 70));
                if pin.distance(p) > 1.5 {
                    painter.line_segment([p, pin], h_stroke);
                    painter.circle_filled(pin, 3.0, Color32::from_rgb(240, 180, 70));
                }
                if pout.distance(p) > 1.5 {
                    painter.line_segment([p, pout], h_stroke);
                    painter.circle_filled(pout, 3.0, Color32::from_rgb(240, 180, 70));
                }
                let r = Rect::from_center_size(p, vec2(6.0, 6.0));
                painter.rect_filled(r, CornerRadius::ZERO, Color32::WHITE);
                painter.rect_stroke(
                    r,
                    CornerRadius::ZERO,
                    Stroke::new(1.0, Color32::from_rgb(40, 130, 220)),
                    StrokeKind::Outside,
                );
            }
            if !self.active_pen_path.closed
                && let (Some(last), Some(hover)) =
                    (self.active_pen_path.anchors.last(), response.hover_pos())
            {
                let lp = self.base_uv_to_screen(last.pos_uv, img_rect);
                painter.line_segment(
                    [lp, hover],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 220, 255, 160)),
                );
            }
        }

        // 9. Canvas Crop overlay with darkened surround + rule of thirds + 8 handles
        if self.active_tool == ComposeTool::Crop {
            let [x0, y0, x1, y1] = self.crop_draft_uv;
            let cr = Rect::from_min_max(
                Self::uv_to_screen([x0, y0], img_rect),
                Self::uv_to_screen([x1, y1], img_rect),
            );
            let shade = Color32::from_rgba_unmultiplied(0, 0, 0, 145);
            // 4 shaded bands around crop rect
            painter.rect_filled(
                Rect::from_min_max(img_rect.min, pos2(img_rect.right(), cr.top())),
                CornerRadius::ZERO,
                shade,
            );
            painter.rect_filled(
                Rect::from_min_max(pos2(img_rect.left(), cr.bottom()), img_rect.max),
                CornerRadius::ZERO,
                shade,
            );
            painter.rect_filled(
                Rect::from_min_max(
                    pos2(img_rect.left(), cr.top()),
                    pos2(cr.left(), cr.bottom()),
                ),
                CornerRadius::ZERO,
                shade,
            );
            painter.rect_filled(
                Rect::from_min_max(
                    pos2(cr.right(), cr.top()),
                    pos2(img_rect.right(), cr.bottom()),
                ),
                CornerRadius::ZERO,
                shade,
            );
            // Rule of thirds
            let third_s = Stroke::new(0.8, Color32::from_rgba_unmultiplied(255, 255, 255, 110));
            for k in 1..=2 {
                let t = k as f32 / 3.0;
                let gx = cr.left() + cr.width() * t;
                let gy = cr.top() + cr.height() * t;
                painter.line_segment([pos2(gx, cr.top()), pos2(gx, cr.bottom())], third_s);
                painter.line_segment([pos2(cr.left(), gy), pos2(cr.right(), gy)], third_s);
            }
            painter.rect_stroke(
                cr,
                CornerRadius::ZERO,
                Stroke::new(1.5, Color32::WHITE),
                StrokeKind::Outside,
            );
            for p in [
                cr.left_top(),
                cr.right_top(),
                cr.right_bottom(),
                cr.left_bottom(),
                pos2(cr.center().x, cr.top()),
                pos2(cr.center().x, cr.bottom()),
                pos2(cr.left(), cr.center().y),
                pos2(cr.right(), cr.center().y),
            ] {
                painter.rect_filled(
                    Rect::from_center_size(p, vec2(7.0, 7.0)),
                    CornerRadius::ZERO,
                    Color32::WHITE,
                );
            }
        }

        // 10. Pending patch lasso & drag arrow
        if self.patch_lasso_uv.len() >= 2 {
            let mut pts: Vec<Pos2> = self
                .patch_lasso_uv
                .iter()
                .map(|&uv| self.base_uv_to_screen(uv, img_rect))
                .collect();
            if pts.len() >= 3 {
                pts.push(pts[0]);
            }
            painter.add(Shape::line(
                pts,
                Stroke::new(1.5, Color32::from_rgb(245, 190, 65)),
            ));
            if let (Some(a), Some(b)) = (self.patch_drag_start_uv, self.patch_drag_current_uv) {
                painter.line_segment(
                    [
                        self.base_uv_to_screen(a, img_rect),
                        self.base_uv_to_screen(b, img_rect),
                    ],
                    Stroke::new(1.5, Color32::from_rgb(90, 220, 150)),
                );
            }
        }

        // 11. Shape creation drag preview (exact Rectangle, Ellipse, and diagonal Line)
        if let (Some(a), Some(b)) = (self.shape_drag_start_uv, self.shape_drag_current_uv) {
            let stroke = Stroke::new(1.5, Color32::from_rgb(130, 195, 255));
            if self.shape_kind_idx == 2 {
                painter.line_segment(
                    [
                        self.base_uv_to_screen(a, img_rect),
                        self.base_uv_to_screen(b, img_rect),
                    ],
                    stroke,
                );
            } else {
                let shift = ctx.input(|i| i.modifiers.shift);
                let alt = ctx.input(|i| i.modifiers.alt);
                let [x0, y0, x1, y1] = compute_marquee_rect_uv(a, b, shift, alt, self.base_dims());
                let r = Rect::from_min_max(
                    self.base_uv_to_screen([x0, y0], img_rect),
                    self.base_uv_to_screen([x1, y1], img_rect),
                );
                if self.shape_kind_idx == 1 {
                    paint_ellipse_outline(painter, r, stroke);
                } else {
                    painter.rect_stroke(r, CornerRadius::ZERO, stroke, StrokeKind::Outside);
                }
            }
        }

        // 12. Clone / Heal source crosshair
        if matches!(
            self.active_tool,
            ComposeTool::CloneStamp | ComposeTool::HealBrush
        ) && let Some(src_uv) = self.clone_source_uv
        {
            let p = self.base_uv_to_screen(src_uv, img_rect);
            let s = Stroke::new(1.3, Color32::from_rgb(90, 220, 150));
            painter.circle_stroke(p, 7.0, s);
            painter.line_segment([p - vec2(10.0, 0.0), p + vec2(10.0, 0.0)], s);
            painter.line_segment([p - vec2(0.0, 10.0), p + vec2(0.0, 10.0)], s);
        }

        // 13. Active brush / liquify cursor ring
        if let Some(hover_pos) = response.hover_pos()
            && img_rect.contains(hover_pos)
        {
            let ring_radius_uv = match self.active_tool {
                ComposeTool::Liquify => Some(self.liquify_radius_uv),
                ComposeTool::PaintBrush
                | ComposeTool::Eraser
                | ComposeTool::CloneStamp
                | ComposeTool::HealBrush
                | ComposeTool::DodgeBurn => Some(self.brush_radius_uv),
                _ => None,
            };
            if let Some(r_uv) = ring_radius_uv {
                let crop_zoom = if self.canvas_view_is_cropped()
                    && let Some([a, b, c, d]) = self.doc.canvas.crop_uv
                {
                    let span = (c - a).abs().min((d - b).abs()).max(0.02);
                    1.0 / span
                } else {
                    1.0
                };
                let r_px = (r_uv * crop_zoom * img_rect.width().min(img_rect.height())).max(3.0);
                painter.circle_stroke(
                    hover_pos,
                    r_px,
                    Stroke::new(1.2, Color32::from_rgba_unmultiplied(245, 245, 245, 210)),
                );
                painter.circle_stroke(
                    hover_pos,
                    (r_px - 1.2).max(1.0),
                    Stroke::new(0.8, Color32::from_rgba_unmultiplied(20, 20, 20, 170)),
                );
            }
        }
    }
}

fn paint_ellipse_outline(painter: &egui::Painter, rect: Rect, stroke: Stroke) {
    let c = rect.center();
    let rx = rect.width() * 0.5;
    let ry = rect.height() * 0.5;
    let steps = 48usize;
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let th = (i as f32 / steps as f32) * std::f32::consts::TAU;
        pts.push(pos2(c.x + rx * th.cos(), c.y + ry * th.sin()));
    }
    painter.add(Shape::line(pts, stroke));
}

fn nice_ruler_step(min_step_px: f32) -> f32 {
    for step in [10.0, 25.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0] {
        if step >= min_step_px {
            return step;
        }
    }
    5000.0
}

pub(super) fn paint_checkerboard(painter: &egui::Painter, rect: Rect, tile_px: f32) {
    painter.rect_filled(rect, CornerRadius::ZERO, CHECKER_DARK);
    let step = tile_px.max(6.0);
    let cols = (rect.width() / step).ceil() as usize;
    let rows = (rect.height() / step).ceil() as usize;
    if cols.saturating_mul(rows) > 4000 {
        return;
    }
    for row in 0..rows {
        let y0 = rect.top() + row as f32 * step;
        let y1 = (y0 + step).min(rect.bottom());
        for col in 0..cols {
            if (row + col) % 2 == 1 {
                let x0 = rect.left() + col as f32 * step;
                let x1 = (x0 + step).min(rect.right());
                painter.rect_filled(
                    Rect::from_min_max(pos2(x0, y0), pos2(x1, y1)),
                    CornerRadius::ZERO,
                    CHECKER_LIGHT,
                );
            }
        }
    }
}
