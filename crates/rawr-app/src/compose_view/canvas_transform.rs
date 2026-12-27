use super::ComposeWorkspaceState;
use super::types::{CropDragHandle, TransformDragHandle};
use crate::i18n::tr;
use egui::{Pos2, Rect, pos2, vec2};
use rawr_core::LayerTransform;

impl ComposeWorkspaceState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn handle_move_transform_interaction(
        &mut self,
        pointer_pos: Option<Pos2>,
        pointer_uv: Option<[f32; 2]>,
        img_rect: Rect,
        drag_started: bool,
        dragged: bool,
        drag_stopped: bool,
        shift_down: bool,
        alt_down: bool,
    ) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            return;
        }

        if drag_started && let (Some(pos), Some(uv)) = (pointer_pos, pointer_uv) {
            let xf = self.doc.layers[idx].transform;
            let corners = self.transform_screen_corners_for_view(&xf, img_rect);
            let handle = hit_test_transform_handle_corners(&corners, pos);
            let pre_doc = self.doc.clone();
            self.stage_pending_undo(tr("Transform Layer"), Some(pre_doc));
            self.active_transform_handle = Some(handle);
            self.active_transform_origin_uv = Some(uv);
            self.active_transform_start = xf;
            let center_scr = self.base_uv_to_screen(xf.forward_map_uv([0.5, 0.5]), img_rect);
            self.active_transform_start_angle = (pos.y - center_scr.y)
                .atan2(pos.x - center_scr.x)
                .to_degrees();
        }

        if dragged
            && let (Some(handle), Some(origin), Some(uv), Some(pos)) = (
                self.active_transform_handle,
                self.active_transform_origin_uv,
                pointer_uv,
                pointer_pos,
            )
        {
            self.snap_lines_h.clear();
            self.snap_lines_v.clear();
            let start = self.active_transform_start;
            let mut next = start;

            match handle {
                TransformDragHandle::Move => {
                    let mut dx = uv[0] - origin[0];
                    let mut dy = uv[1] - origin[1];
                    if shift_down {
                        if dx.abs() >= dy.abs() {
                            dy = 0.0;
                        } else {
                            dx = 0.0;
                        }
                    }
                    let mut off_x = (start.offset_uv[0] + dx).clamp(-1.5, 1.5);
                    let mut off_y = (start.offset_uv[1] + dy).clamp(-1.5, 1.5);

                    // Smart snapping to center, thirds, edges, and active guides
                    if self.doc.canvas.snap_to_guides && !alt_down {
                        let threshold = 0.012;
                        let mut targets_x = vec![0.0_f32, 1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0];
                        targets_x.extend_from_slice(&self.doc.canvas.guides_v);
                        let mut targets_y = vec![0.0_f32, 1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0];
                        targets_y.extend_from_slice(&self.doc.canvas.guides_h);

                        let half_w = 0.5 * start.scale[0].abs();
                        let half_h = 0.5 * start.scale[1].abs();
                        let cx = 0.5 + off_x;
                        let cy = 0.5 + off_y;

                        let x_probes = [cx, cx - half_w, cx + half_w];
                        let mut best_dx: f32 = threshold + 1.0;
                        let mut snap_x_line: Option<f32> = None;
                        for probe in x_probes {
                            for &t in &targets_x {
                                let d = t - probe;
                                if d.abs() < best_dx.abs() && d.abs() <= threshold {
                                    best_dx = d;
                                    snap_x_line = Some(t);
                                }
                            }
                        }
                        if let Some(sx) = snap_x_line {
                            off_x += best_dx;
                            self.snap_lines_v.push(sx);
                        }

                        let y_probes = [cy, cy - half_h, cy + half_h];
                        let mut best_dy: f32 = threshold + 1.0;
                        let mut snap_y_line: Option<f32> = None;
                        for probe in y_probes {
                            for &t in &targets_y {
                                let d = t - probe;
                                if d.abs() < best_dy.abs() && d.abs() <= threshold {
                                    best_dy = d;
                                    snap_y_line = Some(t);
                                }
                            }
                        }
                        if let Some(sy) = snap_y_line {
                            off_y += best_dy;
                            self.snap_lines_h.push(sy);
                        }
                    }

                    next.offset_uv = [off_x, off_y];
                }

                TransformDragHandle::Rotate => {
                    let center_scr =
                        self.base_uv_to_screen(start.forward_map_uv([0.5, 0.5]), img_rect);
                    let cur_ang = (pos.y - center_scr.y)
                        .atan2(pos.x - center_scr.x)
                        .to_degrees();
                    let mut deg =
                        start.rotation_deg + (cur_ang - self.active_transform_start_angle);
                    // Wrap to [-180, 180]
                    while deg > 180.0 {
                        deg -= 360.0;
                    }
                    while deg < -180.0 {
                        deg += 360.0;
                    }
                    if shift_down {
                        deg = (deg / 15.0).round() * 15.0;
                    }
                    next.rotation_deg = deg;
                }

                TransformDragHandle::CornerTL
                | TransformDragHandle::CornerTR
                | TransformDragHandle::CornerBR
                | TransformDragHandle::CornerBL
                | TransformDragHandle::EdgeTop
                | TransformDragHandle::EdgeRight
                | TransformDragHandle::EdgeBottom
                | TransformDragHandle::EdgeLeft => {
                    apply_scale_handle_drag(&start, handle, uv, shift_down, alt_down, &mut next);
                }
            }

            self.doc.layers[idx].transform = next;
            self.mark_doc_dirty();
        }

        if drag_stopped {
            self.active_transform_handle = None;
            self.active_transform_origin_uv = None;
            self.snap_lines_h.clear();
            self.snap_lines_v.clear();
            self.commit_pending_undo();
        }
    }

    pub(super) fn handle_crop_interaction(
        &mut self,
        pointer_pos: Option<Pos2>,
        pointer_uv: Option<[f32; 2]>,
        img_rect: Rect,
        drag_started: bool,
        dragged: bool,
        drag_stopped: bool,
    ) {
        if drag_started && let (Some(pos), Some(uv)) = (pointer_pos, pointer_uv) {
            let [x0, y0, x1, y1] = self.crop_draft_uv;
            let tl = Self::uv_to_screen([x0, y0], img_rect);
            let tr = Self::uv_to_screen([x1, y0], img_rect);
            let br = Self::uv_to_screen([x1, y1], img_rect);
            let bl = Self::uv_to_screen([x0, y1], img_rect);
            let top = pos2(0.5 * (tl.x + tr.x), tl.y);
            let bot = pos2(0.5 * (bl.x + br.x), bl.y);
            let lft = pos2(tl.x, 0.5 * (tl.y + bl.y));
            let rgt = pos2(tr.x, 0.5 * (tr.y + br.y));
            let r = 11.0;
            let handle = if pos.distance(tl) <= r {
                CropDragHandle::TL
            } else if pos.distance(tr) <= r {
                CropDragHandle::TR
            } else if pos.distance(br) <= r {
                CropDragHandle::BR
            } else if pos.distance(bl) <= r {
                CropDragHandle::BL
            } else if pos.distance(top) <= r {
                CropDragHandle::Top
            } else if pos.distance(rgt) <= r {
                CropDragHandle::Right
            } else if pos.distance(bot) <= r {
                CropDragHandle::Bottom
            } else if pos.distance(lft) <= r {
                CropDragHandle::Left
            } else {
                CropDragHandle::Move
            };
            self.crop_drag_handle = Some(handle);
            self.crop_drag_origin_uv = Some(uv);
            self.crop_drag_start_rect = self.crop_draft_uv;
        }
        if dragged
            && let (Some(handle), Some(orig), Some(uv)) =
                (self.crop_drag_handle, self.crop_drag_origin_uv, pointer_uv)
        {
            let [sx0, sy0, sx1, sy1] = self.crop_drag_start_rect;
            let mut r = [sx0, sy0, sx1, sy1];
            let min_span = 0.04;
            match handle {
                CropDragHandle::Move => {
                    let w = sx1 - sx0;
                    let h = sy1 - sy0;
                    let dx = uv[0] - orig[0];
                    let dy = uv[1] - orig[1];
                    let nx0 = (sx0 + dx).clamp(0.0, 1.0 - w);
                    let ny0 = (sy0 + dy).clamp(0.0, 1.0 - h);
                    r = [nx0, ny0, nx0 + w, ny0 + h];
                }
                CropDragHandle::TL => {
                    r[0] = uv[0].clamp(0.0, sx1 - min_span);
                    r[1] = uv[1].clamp(0.0, sy1 - min_span);
                }
                CropDragHandle::TR => {
                    r[2] = uv[0].clamp(sx0 + min_span, 1.0);
                    r[1] = uv[1].clamp(0.0, sy1 - min_span);
                }
                CropDragHandle::BR => {
                    r[2] = uv[0].clamp(sx0 + min_span, 1.0);
                    r[3] = uv[1].clamp(sy0 + min_span, 1.0);
                }
                CropDragHandle::BL => {
                    r[0] = uv[0].clamp(0.0, sx1 - min_span);
                    r[3] = uv[1].clamp(sy0 + min_span, 1.0);
                }
                CropDragHandle::Top => r[1] = uv[1].clamp(0.0, sy1 - min_span),
                CropDragHandle::Bottom => r[3] = uv[1].clamp(sy0 + min_span, 1.0),
                CropDragHandle::Left => r[0] = uv[0].clamp(0.0, sx1 - min_span),
                CropDragHandle::Right => r[2] = uv[0].clamp(sx0 + min_span, 1.0),
            }
            self.crop_draft_uv = r;
            if self.crop_target_aspect().is_some() && !matches!(handle, CropDragHandle::Move) {
                self.enforce_crop_aspect();
            }
        }
        if drag_stopped {
            self.crop_drag_handle = None;
            self.crop_drag_origin_uv = None;
        }
    }
}

#[cfg(test)]
pub(super) fn transform_screen_corners(xf: &LayerTransform, img_rect: Rect) -> [Pos2; 4] {
    [
        ComposeWorkspaceState::uv_to_screen(xf.forward_map_uv([0.0, 0.0]), img_rect),
        ComposeWorkspaceState::uv_to_screen(xf.forward_map_uv([1.0, 0.0]), img_rect),
        ComposeWorkspaceState::uv_to_screen(xf.forward_map_uv([1.0, 1.0]), img_rect),
        ComposeWorkspaceState::uv_to_screen(xf.forward_map_uv([0.0, 1.0]), img_rect),
    ]
}

pub(super) fn transform_screen_edges(c: &[Pos2; 4]) -> [Pos2; 4] {
    [
        pos2(0.5 * (c[0].x + c[1].x), 0.5 * (c[0].y + c[1].y)),
        pos2(0.5 * (c[1].x + c[2].x), 0.5 * (c[1].y + c[2].y)),
        pos2(0.5 * (c[2].x + c[3].x), 0.5 * (c[2].y + c[3].y)),
        pos2(0.5 * (c[3].x + c[0].x), 0.5 * (c[3].y + c[0].y)),
    ]
}

pub(super) fn transform_rotate_handle_pos(c: &[Pos2; 4]) -> Pos2 {
    let top_mid = pos2(0.5 * (c[0].x + c[1].x), 0.5 * (c[0].y + c[1].y));
    let center = pos2(
        0.25 * (c[0].x + c[1].x + c[2].x + c[3].x),
        0.25 * (c[0].y + c[1].y + c[2].y + c[3].y),
    );
    let v = top_mid - center;
    let len = v.length();
    let dir = if len > 1e-3 { v / len } else { vec2(0.0, -1.0) };
    top_mid + dir * 20.0
}

#[cfg(test)]
pub(super) fn hit_test_transform_handle(
    xf: &LayerTransform,
    pointer_pos: Pos2,
    img_rect: Rect,
) -> TransformDragHandle {
    let corners = transform_screen_corners(xf, img_rect);
    hit_test_transform_handle_corners(&corners, pointer_pos)
}

fn hit_test_transform_handle_corners(
    corners: &[Pos2; 4],
    pointer_pos: Pos2,
) -> TransformDragHandle {
    let edges = transform_screen_edges(corners);
    let rot_pt = transform_rotate_handle_pos(corners);
    let r = 10.0;

    if pointer_pos.distance(rot_pt) <= r {
        return TransformDragHandle::Rotate;
    }
    let corner_handles = [
        TransformDragHandle::CornerTL,
        TransformDragHandle::CornerTR,
        TransformDragHandle::CornerBR,
        TransformDragHandle::CornerBL,
    ];
    for (pt, h) in corners.iter().zip(corner_handles) {
        if pointer_pos.distance(*pt) <= r {
            return h;
        }
    }
    let edge_handles = [
        TransformDragHandle::EdgeTop,
        TransformDragHandle::EdgeRight,
        TransformDragHandle::EdgeBottom,
        TransformDragHandle::EdgeLeft,
    ];
    for (pt, h) in edges.iter().zip(edge_handles) {
        if pointer_pos.distance(*pt) <= r {
            return h;
        }
    }
    TransformDragHandle::Move
}

pub(super) fn apply_scale_handle_drag(
    start: &LayerTransform,
    handle: TransformDragHandle,
    pointer_uv: [f32; 2],
    lock_aspect: bool,
    from_center: bool,
    out: &mut LayerTransform,
) {
    let rad = start.rotation_deg.to_radians();
    let cos_r = rad.cos();
    let sin_r = rad.sin();
    // Unrotate a canvas delta into layer-aligned axis space.
    let to_local_axes =
        |dx: f32, dy: f32| -> (f32, f32) { (dx * cos_r + dy * sin_r, -dx * sin_r + dy * cos_r) };

    let (anchor_src, affect_x, affect_y, sign_x, sign_y) = match handle {
        TransformDragHandle::CornerTL => ([1.0_f32, 1.0_f32], true, true, -1.0_f32, -1.0_f32),
        TransformDragHandle::CornerTR => ([0.0, 1.0], true, true, 1.0, -1.0),
        TransformDragHandle::CornerBR => ([0.0, 0.0], true, true, 1.0, 1.0),
        TransformDragHandle::CornerBL => ([1.0, 0.0], true, true, -1.0, 1.0),
        TransformDragHandle::EdgeTop => ([0.5, 1.0], false, true, 0.0, -1.0),
        TransformDragHandle::EdgeRight => ([0.0, 0.5], true, false, 1.0, 0.0),
        TransformDragHandle::EdgeBottom => ([0.5, 0.0], false, true, 0.0, 1.0),
        TransformDragHandle::EdgeLeft => ([1.0, 0.5], true, false, -1.0, 0.0),
        TransformDragHandle::Move | TransformDragHandle::Rotate => return,
    };

    let mut new_sx = start.scale[0];
    let mut new_sy = start.scale[1];

    if from_center {
        let center_uv = start.forward_map_uv([0.5, 0.5]);
        let (lx, ly) = to_local_axes(pointer_uv[0] - center_uv[0], pointer_uv[1] - center_uv[1]);
        if affect_x {
            new_sx = (2.0 * lx * sign_x).abs().clamp(0.05, 6.0);
        }
        if affect_y {
            new_sy = (2.0 * ly * sign_y).abs().clamp(0.05, 6.0);
        }
    } else {
        let anchor_canvas = start.forward_map_uv(anchor_src);
        let (lx, ly) = to_local_axes(
            pointer_uv[0] - anchor_canvas[0],
            pointer_uv[1] - anchor_canvas[1],
        );
        if affect_x {
            new_sx = (lx * sign_x).abs().clamp(0.05, 6.0);
        }
        if affect_y {
            new_sy = (ly * sign_y).abs().clamp(0.05, 6.0);
        }
    }

    if lock_aspect && affect_x && affect_y {
        let rx = new_sx / start.scale[0].abs().max(1e-3);
        let ry = new_sy / start.scale[1].abs().max(1e-3);
        let r = if (rx - 1.0).abs() >= (ry - 1.0).abs() {
            rx
        } else {
            ry
        };
        new_sx = (start.scale[0].abs() * r).clamp(0.05, 6.0);
        new_sy = (start.scale[1].abs() * r).clamp(0.05, 6.0);
    }

    out.scale = [new_sx, new_sy];

    if !from_center {
        // Re-pin opposite anchor so scaling happens cleanly from the opposite corner/edge.
        let anchor_before = start.forward_map_uv(anchor_src);
        let anchor_after = out.forward_map_uv(anchor_src);
        out.offset_uv[0] += anchor_before[0] - anchor_after[0];
        out.offset_uv[1] += anchor_before[1] - anchor_after[1];
    }
}
